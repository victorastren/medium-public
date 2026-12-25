"""Data structures and loaders for R19, X23, and D25 spiral-arm models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .geometry import evaluate_kinked_log_spiral, evaluate_log_spiral

MODEL_COLORS = {
    "R19": "#1f6fb2",       # Blue
    "X23": "#b8298e",       # Magenta
    "X23_ob2": "#7e57c2",   # Muted violet for supplementary OB2 fits
    "D25": "#e07a1d",       # Orange
}

CANONICAL_ARM_COLORS = {
    "3-kpc": "#8c6d31",
    "Norma": "#d62728",
    "Scutum-Centaurus": "#2ca02c",
    "Sagittarius-Carina": "#9467bd",
    "Local": "#17becf",
    "Perseus": "#1f77b4",
    "Outer": "#e377c2",
}


def default_models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "models"


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def _parse_optional_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
        return None
    return float(val)


@dataclass(frozen=True)
class SpiralSegment:
    """Published analytical spiral-arm segment with provenance and uncertainties."""

    model_id: str
    variant: str
    segment_id: str
    arm_name: str
    canonical_arm: str
    parent_arm_id: str
    tracer: str
    geometry_type: str
    n_sources: int | None
    reference_radius_kpc: float
    reference_azimuth_deg: float
    pitch_low_deg: float
    pitch_high_deg: float
    azimuth_min_deg: float
    azimuth_max_deg: float
    width_kpc: float | None
    sigma_ref_radius_kpc: float
    sigma_ref_azimuth_deg: float
    ref_azimuth_fixed: bool
    sigma_pitch_low_deg: float
    sigma_pitch_high_deg: float
    shared_pitch: bool
    sigma_width_kpc: float | None
    native_solar_radius_kpc: float
    constraint_category: str
    source_doi: str
    source_table: str
    source_figure: str
    notes: str
    n_sources_total: int | None = None
    n_sources_fit_sample: int | None = None
    n_sources_arm: int | None = None
    ln_r0: float | None = None
    sigma_ln_r0: float | None = None

    @property
    def has_single_pitch(self) -> bool:
        return abs(self.pitch_low_deg - self.pitch_high_deg) < 1e-12

    def radius(self, beta_deg: np.ndarray | float) -> np.ndarray:
        """Evaluate Galactocentric radius R(beta) in kpc."""
        if self.geometry_type == "kinked_log_spiral":
            return evaluate_kinked_log_spiral(
                beta_deg,
                self.reference_radius_kpc,
                self.reference_azimuth_deg,
                self.pitch_low_deg,
                self.pitch_high_deg,
            )
        return evaluate_log_spiral(
            beta_deg,
            self.reference_radius_kpc,
            self.reference_azimuth_deg,
            self.pitch_low_deg,
        )


def _parse_optional_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
        return None
    return int(round(float(val)))


def load_segments_csv(path: str | Path) -> list[SpiralSegment]:
    """Load SpiralSegment objects from a model CSV table."""
    df = pd.read_csv(path)
    segments: list[SpiralSegment] = []
    for row in df.to_dict(orient="records"):
        n_arm = _parse_optional_int(row.get("n_sources_arm"))
        n_fit = _parse_optional_int(row.get("n_sources_fit_sample"))
        n_tot = _parse_optional_int(row.get("n_sources_total"))
        n_raw = _parse_optional_int(row.get("n_sources"))
        # For catalogs without per-arm assignment (e.g., D25), leave n_sources_arm=None
        # and store the fit-interval sample count separately from the total sample.
        if n_raw is not None:
            n_sources = n_raw
            if n_arm is None:
                n_arm = n_raw
        else:
            n_sources = n_arm
        segments.append(
            SpiralSegment(
                model_id=str(row["model_id"]),
                variant=str(row["variant"]),
                segment_id=str(row["segment_id"]),
                arm_name=str(row["arm_name"]),
                canonical_arm=str(row["canonical_arm"]),
                parent_arm_id=str(row["parent_arm_id"]),
                tracer=str(row["tracer"]),
                geometry_type=str(row["geometry_type"]),
                n_sources=n_sources,
                reference_radius_kpc=float(row["reference_radius_kpc"]),
                reference_azimuth_deg=float(row["reference_azimuth_deg"]),
                pitch_low_deg=float(row["pitch_low_deg"]),
                pitch_high_deg=float(row["pitch_high_deg"]),
                azimuth_min_deg=float(row["azimuth_min_deg"]),
                azimuth_max_deg=float(row["azimuth_max_deg"]),
                width_kpc=_parse_optional_float(row.get("width_kpc")),
                sigma_ref_radius_kpc=float(row["sigma_ref_radius_kpc"]),
                sigma_ref_azimuth_deg=float(row["sigma_ref_azimuth_deg"]),
                ref_azimuth_fixed=_parse_bool(row["ref_azimuth_fixed"]),
                sigma_pitch_low_deg=float(row["sigma_pitch_low_deg"]),
                sigma_pitch_high_deg=float(row["sigma_pitch_high_deg"]),
                shared_pitch=_parse_bool(row["shared_pitch"]),
                sigma_width_kpc=_parse_optional_float(row.get("sigma_width_kpc")),
                native_solar_radius_kpc=float(row["native_solar_radius_kpc"]),
                constraint_category=str(row["constraint_category"]),
                source_doi=str(row["source_doi"]),
                source_table=str(row["source_table"]),
                source_figure=str(row["source_figure"]),
                notes=str(row.get("notes", "")),
                n_sources_total=n_tot,
                n_sources_fit_sample=n_fit,
                n_sources_arm=n_arm,
                ln_r0=_parse_optional_float(row.get("ln_r0")),
                sigma_ln_r0=_parse_optional_float(row.get("sigma_ln_r0")),
            )
        )
    return segments


def load_all_models(models_dir: str | Path | None = None) -> dict[str, list[SpiralSegment]]:
    """Load R19_fitted, X23_maser, X23_ob2, and D25_fitted parameter sets."""
    base = default_models_dir() if models_dir is None else Path(models_dir)
    return {
        "R19_fitted": load_segments_csv(base / "reid_2019.csv"),
        "X23_maser": load_segments_csv(base / "xu_2023_maser.csv"),
        "X23_ob2": load_segments_csv(base / "xu_2023_ob2.csv"),
        "D25_fitted": load_segments_csv(base / "drimmel_2025.csv"),
    }


def load_connections(models_dir: str | Path | None = None) -> dict[str, Any]:
    """Load qualitative morphological connection provenance YAML."""
    base = default_models_dir() if models_dir is None else Path(models_dir)
    with open(base / "model_connections.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

