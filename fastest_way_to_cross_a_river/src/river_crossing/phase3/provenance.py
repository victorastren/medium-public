"""Input provenance, SHA-256 checksums, and Phase 3 execution metadata recorder (Section 14.1)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from typing import Any
import numpy as np
import pandas as pd
import scipy

from .config import Phase3Config

REQUIRED_PHASE2B_INPUTS: tuple[str, ...] = (
    "profiles/mean_velocity_profiles.csv",
    "profiles/transect_binned_profiles.parquet",
    "bathymetry/bathymetry_profiles.csv",
    "bathymetry/cross_section_geometry.csv",
    "bathymetry/bank_position_estimates.csv",
    "bathymetry/navigable_width_sensitivity.csv",
    "reconstruction/near_bank_scenarios.csv",
    "reconstruction/reconstructed_profiles.csv",
    "reconstruction/reconstruction_metadata.json",
    "uncertainty/bootstrap_profiles.nc",
    "uncertainty/bootstrap_summary.csv",
    "uncertainty/profile_statistics.csv",
    "comparisons/session_summary.csv",
    "comparisons/analytical_profile_fits.csv",
    "comparisons/shared_shape_comparison.csv",
    "comparisons/navigation_integration_validation.csv",
)


def sha256_of_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file without loading it all at once."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def detect_git_commit(project_root: Path) -> str:
    """Return short or full Git commit hash if inside a Git repository, else 'unknown'."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def build_phase3_execution_metadata(
    config: Phase3Config,
    *,
    executed_tasks: list[str] | None = None,
    extra_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble input provenance, library versions, checksums, and solver settings (Section 14.1)."""
    p2_dir = config.phase2_dir
    input_checksums: dict[str, str] = {}
    missing_inputs: list[str] = []

    for rel in REQUIRED_PHASE2B_INPUTS:
        fp = p2_dir / rel
        if fp.is_file():
            input_checksums[rel] = sha256_of_file(fp)
        else:
            missing_inputs.append(rel)

    cfg_sha = sha256_of_file(config.toml_path) if config.toml_path.is_file() else "missing"

    meta: dict[str, Any] = {
        "project": "What Is the Fastest Way to Cross a River? (Part I) - Phase 3 & 3E",
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": config.mode,
        "git_commit": detect_git_commit(config.project_root),
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        "configuration": {
            "path": str(config.toml_path.relative_to(config.project_root)),
            "sha256": cfg_sha,
            "contents": config.raw_dict,
        },
        "random_seeds": {
            "uncertainty_seed": int(config.uncertainty["random_seed"]),
        },
        "numerical_tolerances": dict(config.numerics),
        "solver_settings": {
            "longitudinal_quadrature": "adaptive_quad_plus_ppoly_knot_subdivision_and_alpha_transform",
            "zermelo_ode_method": "DOP853",
            "shooting_scan_sizes": list(config.shooting["heading_scan_sizes"]),
            "direct_control_collocation": "piecewise_linear_heading_or_omega_trapezoidal_SLSQP",
            "hjb_scheme": "monotone_state_constrained_semi_lagrangian_rk2_bilinear",
            "dynamic_boat_model": "newtonian_point_mass_isotropic_quadratic_drag_DOP853_and_SLSQP",
        },
        "phase2b_source_provenance": {
            "phase2_root": str(p2_dir.relative_to(config.project_root)),
            "read_only": True,
            "input_file_sha256": input_checksums,
            "missing_or_invalid_inputs": missing_inputs,
        },
        "executed_tasks": executed_tasks if executed_tasks is not None else [],
    }
    if extra_diagnostics:
        meta["diagnostics"] = extra_diagnostics
    return meta


def write_phase3_execution_metadata(
    config: Phase3Config,
    *,
    executed_tasks: list[str] | None = None,
    extra_diagnostics: dict[str, Any] | None = None,
) -> Path:
    """Write or merge `outputs/phase3/phase3_execution_metadata.json` cleanly."""
    out_path = config.phase3_dir / "phase3_execution_metadata.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prior_tasks: list[str] = []
    prior_diag: dict[str, Any] = {}
    if out_path.is_file():
        try:
            with open(out_path, "r", encoding="utf-8") as f_old:
                old = json.load(f_old)
            prior_tasks = [str(t) for t in old.get("executed_tasks", [])]
            if isinstance(old.get("diagnostics"), dict):
                prior_diag.update(old["diagnostics"])
        except Exception:
            pass

    merged_tasks = list(dict.fromkeys(prior_tasks + (executed_tasks or [])))
    if extra_diagnostics:
        prior_diag.update(extra_diagnostics)

    payload = build_phase3_execution_metadata(
        config,
        executed_tasks=merged_tasks,
        extra_diagnostics=prior_diag if prior_diag else None,
    )
    with open(out_path, "w", encoding="utf-8") as f_out:
        json.dump(payload, f_out, indent=2)
    return out_path

