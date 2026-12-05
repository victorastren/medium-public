#!/usr/bin/env python3
"""
Master runner script to generate all 3 publication figures for:
"How Long to Fall to the Sun's Center? From analytical approximations to a realistic solar model"

Can be run directly from any directory:
    python3 generate_all_figures.py
or with a custom output directory:
    python3 generate_all_figures.py /path/to/output_dir
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
DEFAULT_IMAGES_DIR = PROJECT_DIR / "images"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _load_module(module_name: str) -> Any:
    """Import a sibling calculation or plotting module cleanly."""
    return importlib.import_module(module_name)


main_pipeline = _load_module("main")
fig1_mass = _load_module("plot_solar_mass_distribution")
fig2_traj = _load_module("plot_radial_trajectories")
fig3_kin = _load_module("plot_acceleration_and_speed")


def ensure_outputs_exist(outputs_dir: Path = OUTPUTS_DIR) -> None:
    """Run the numerical calculation pipeline if precomputed CSV datasets are missing."""
    required = (
        "solar_model.csv",
        "trajectories.csv",
        "radial_profiles.csv",
        "model_comparison.csv",
    )
    if not all((outputs_dir / name).exists() for name in required):
        print("Precomputed CSV outputs missing; running numerical pipeline first...")
        main_pipeline.run_pipeline(outputs_dir=outputs_dir)


def generate_all(output_dir: Path | str | None = None) -> bool:
    """Render Figures 1–3 to output_dir (defaults to images/)."""
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_IMAGES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    ensure_outputs_exist()

    print("=" * 74)
    print(" How Long to Fall to the Sun's Center? - Figure Generation Pipeline")
    print(f" Target Directory: {target_dir}")
    print("=" * 74)

    specs = [
        (
            "1. The Internal Mass Distribution of the Sun",
            "fig01_solar_mass_distribution.png",
            fig1_mass.create_figure,
        ),
        (
            "2. Free-Fall Trajectories Inside the Sun",
            "fig02_radial_trajectories.png",
            fig2_traj.create_figure,
        ),
        (
            "3. Gravitational Acceleration and Speed Inside the Sun",
            "fig03_acceleration_and_speed.png",
            fig3_kin.create_figure,
        ),
    ]

    total_start = time.time()
    success_count = 0
    total_count = len(specs)

    for idx, (title, filename, fn) in enumerate(specs, start=1):
        target_path = target_dir / filename
        print(f"\n[{idx}/{total_count}] Generating: {title}...")
        t0 = time.time()
        try:
            fn(target_path)
            dt = time.time() - t0
            size_kb = target_path.stat().st_size / 1024.0
            print(f"      ✓ Saved to {filename} ({size_kb:.1f} KB in {dt:.2f}s)")
            success_count += 1
        except Exception as exc:
            print(f"      ✗ FAILED to generate {filename}: {exc}")

    total_time = time.time() - total_start
    print("\n" + "=" * 74)
    print(f" Pipeline Complete: {success_count}/{total_count} figures generated in {total_time:.2f}s.")
    print("=" * 74)
    return success_count == total_count


if __name__ == "__main__":
    cli_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    custom_out = cli_args[0] if cli_args else None
    sys.exit(0 if generate_all(custom_out) else 1)
