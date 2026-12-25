"""Observational catalog loaders, quality checks, and coordinate projections (Experiment B)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactic_quadrant,
    galactocentric_cartesian_to_polar,
    heliocentric_to_galactocentric,
)

# Exact Hipparcos/IAU J2000 (ICRS/FK5) -> Galactic rotation matrix
_EQ_TO_GAL_MATRIX = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ],
    dtype=float,
)


def default_catalogs_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "catalogs"


def parse_sexagesimal_hms(s: str) -> float:
    parts = str(s).strip().split()
    h, m, sec = float(parts[0]), float(parts[1]), float(parts[2])
    return 15.0 * (h + m / 60.0 + sec / 3600.0)


def parse_sexagesimal_dms(s: str) -> float:
    s_clean = str(s).strip()
    sign = -1.0 if s_clean.startswith("-") else 1.0
    parts = s_clean.lstrip("+-").split()
    d, m, sec = float(parts[0]), float(parts[1]), float(parts[2])
    return sign * (d + m / 60.0 + sec / 3600.0)


def equatorial_j2000_to_galactic(
    ra_deg: np.ndarray | float,
    dec_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert equatorial J2000 (RA, Dec) in degrees to Galactic (l, b) in degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    vec = np.stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)], axis=0)
    gal = _EQ_TO_GAL_MATRIX @ vec
    b = np.arcsin(np.clip(gal[2], -1.0, 1.0))
    l = np.arctan2(gal[1], gal[0]) % (2.0 * math.pi)
    return np.rad2deg(l), np.rad2deg(b)


def _read_vizier_tsv(path: Path) -> pd.DataFrame:
    """Read a VizieR ASU-TSV file, stripping '#' comments, units row, and separator row."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f if not ln.startswith("#") and ln.strip() != ""]
    if len(lines) < 4:
        raise ValueError(f"Unexpectedly short VizieR TSV file: {path}")
    header = [c.strip() for c in lines[0].split("\t")]
    # Skip units row (lines[1]) and dashed separator row (lines[2])
    data_rows = []
    for ln in lines[3:]:
        parts = ln.split("\t")
        if len(parts) < len(header):
            parts.extend([""] * (len(header) - len(parts)))
        data_rows.append([p.strip() for p in parts[: len(header)]])
    return pd.DataFrame(data_rows, columns=header)


def load_xu2023_masers(
    path: str | Path | None = None,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Load Xu et al. (2023) HMSFR maser catalog (J/ApJ/947/54/table1) and project to (X, Y, Z)."""
    file_path = default_catalogs_dir() / "xu2023_masers.tsv" if path is None else Path(path)
    df = _read_vizier_tsv(file_path)

    for col in ("plx", "e_plx", "pmE", "e_pmE", "pmN", "e_pmN", "VLSR", "e_VLSR", "R19"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ra_deg"] = df["RAJ2000"].apply(parse_sexagesimal_hms)
    df["dec_deg"] = df["DEJ2000"].apply(parse_sexagesimal_dms)
    l_deg, b_deg = equatorial_j2000_to_galactic(df["ra_deg"].to_numpy(), df["dec_deg"].to_numpy())
    df["glon_deg"] = l_deg
    df["glat_deg"] = b_deg

    # Naive parallax inversion distance (tracked alongside fractional error f_plx)
    df["dist_kpc"] = 1.0 / df["plx"]
    df["e_dist_kpc"] = df["e_plx"] / (df["plx"] ** 2)
    df["frac_err_plx"] = df["e_plx"] / df["plx"]
    df["in_r19_overlap"] = df["R19"].isin([1, 2])
    df["is_high_precision"] = df["frac_err_plx"] < 0.20
    df["is_assigned_arm"] = ~df["Arm"].isin(["???", ""])

    x, y = heliocentric_to_galactocentric(
        df["dist_kpc"].to_numpy(),
        df["glon_deg"].to_numpy(),
        df["glat_deg"].to_numpy(),
        solar_radius_kpc=solar_radius_kpc,
    )
    r_pc, beta_deg = galactocentric_cartesian_to_polar(x, y)
    z_kpc = df["dist_kpc"].to_numpy() * np.sin(np.deg2rad(df["glat_deg"].to_numpy()))

    df["x_kpc"] = x
    df["y_kpc"] = y
    df["z_kpc"] = z_kpc
    df["r_gal_kpc"] = r_pc
    df["beta_deg"] = beta_deg
    df["quadrant"] = galactic_quadrant(df["glon_deg"].to_numpy())
    df["tracer"] = "HMSFR_maser"
    return df


def load_skowron2025_cepheids(
    path: str | Path | None = None,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    max_disk_dist_kpc: float = 25.0,
) -> pd.DataFrame:
    """Load Skowron et al. (2025) mid-IR classical Cepheid catalog (J/ApJS/278/57)."""
    file_path = default_catalogs_dir() / "skowron2025_cepheids.tsv" if path is None else Path(path)
    df = _read_vizier_tsv(file_path)

    num_cols = ("GLON", "GLAT", "Period", "Dist", "e_Dist", "Aw1", "Age", "Q", "mu", "e_mu")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["glon_deg"] = df["GLON"]
    df["glat_deg"] = df["GLAT"]
    df["dist_kpc"] = df["Dist"] / 1000.0
    df["e_dist_kpc"] = df["e_Dist"] / 1000.0
    df["frac_err_dist"] = df["e_Dist"] / df["Dist"]
    df["is_disk_valid"] = df["dist_kpc"] <= max_disk_dist_kpc
    df["has_quality_q"] = df["Q"].notna()
    df["is_quality_q5"] = df["Q"].lt(5.0).fillna(False)
    df["is_age_lt100"] = df["Age"] < 100.0
    df["is_age_20_60"] = (df["Age"] >= 20.0) & (df["Age"] <= 60.0)

    x, y = heliocentric_to_galactocentric(
        df["dist_kpc"].to_numpy(),
        df["glon_deg"].to_numpy(),
        df["glat_deg"].to_numpy(),
        solar_radius_kpc=solar_radius_kpc,
    )
    r_pc, beta_deg = galactocentric_cartesian_to_polar(x, y)
    # Also compute native D25 azimuth (R_sun = 8.277 kpc) for exact D25 fit-domain selection
    x_d25, y_d25 = heliocentric_to_galactocentric(
        df["dist_kpc"].to_numpy(),
        df["glon_deg"].to_numpy(),
        df["glat_deg"].to_numpy(),
        solar_radius_kpc=8.277,
    )
    _, beta_d25_deg = galactocentric_cartesian_to_polar(x_d25, y_d25)
    z_kpc = df["dist_kpc"].to_numpy() * np.sin(np.deg2rad(df["glat_deg"].to_numpy()))

    df["x_kpc"] = x
    df["y_kpc"] = y
    df["z_kpc"] = z_kpc
    df["r_gal_kpc"] = r_pc
    df["beta_deg"] = beta_deg
    df["beta_d25_native_deg"] = beta_d25_deg
    df["in_d25_native_domain"] = (beta_d25_deg >= -90.0) & (beta_d25_deg <= 0.0)
    df["quadrant"] = galactic_quadrant(df["glon_deg"].to_numpy())
    df["tracer"] = "Classical_Cepheid"
    return df

