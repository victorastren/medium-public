#!/usr/bin/env python3
"""
Master runner script to generate all 6 publication figures for:
"Why Are the Two Sides of the Moon So Different? From ancient volcanic activity to the discovery of hidden radioactive heat sources"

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

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _load_module(module_name: str) -> Any:
    """Import a sibling plotting module cleanly."""
    return importlib.import_module(module_name)


fig12_dichotomy = _load_module("plot_lunar_hemispheric_dichotomy")
fig3_lmo = _load_module("plot_lunar_magma_ocean_crystallization")
fig4_volcanism = _load_module("plot_asymmetric_lunar_volcanism")
fig5_heat_flow = _load_module("plot_lunar_heat_flow_measurements")
fig6_enrichment = _load_module("plot_subcrustal_radioactive_enrichment")


def generate_all(
    output_dir: Path | str | None = None,
    dpi: int = 250,
    n_disk_px: int = 900,
) -> bool:
    """Render Figures 1-6 to output_dir (defaults to images/)."""
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_IMAGES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(" Why Are the Two Sides of the Moon So Different? - Figure Generation")
    print(f" Target Directory: {target_dir}")
    print("=" * 76)

    total_start = time.time()
    success_count = 0
    total_count = 6

    # Figures 1 & 2 share global planetary dataset loading and orthographic grids
    f01 = target_dir / "fig01_lunar_surface_and_topography.png"
    f02 = target_dir / "fig02_lunar_crust_and_thorium.png"
    print("\n[1-2/6] Generating: Lunar Surface Appearance, Topography, Crust & Thorium...")
    t0 = time.time()
    try:
        fig12_dichotomy.create_figures(
            fig01_path=f01,
            fig02_path=f02,
            n_disk_px=n_disk_px,
            dpi=dpi,
        )
        dt = time.time() - t0
        print(
            f"      ✓ Saved {f01.name} ({f01.stat().st_size / 1024.0:.1f} KB) & "
            f"{f02.name} ({f02.stat().st_size / 1024.0:.1f} KB) in {dt:.2f}s"
        )
        success_count += 2
    except Exception as exc:
        print(f"      ✗ FAILED to generate Figures 1-2: {exc}")

    single_specs = [
        (
            3,
            "3. Crystallization of the Lunar Magma Ocean",
            "fig03_lunar_magma_ocean_crystallization.png",
            fig3_lmo.create_figure,
        ),
        (
            4,
            "4. Physical Mechanisms of Asymmetric Lunar Volcanism",
            "fig04_asymmetric_lunar_volcanism.png",
            fig4_volcanism.create_figure,
        ),
        (
            5,
            "5. Measuring the Moon's Internal Heat",
            "fig05_lunar_heat_flow_measurements.png",
            fig5_heat_flow.create_figure,
        ),
        (
            6,
            "6. Evidence for Subcrustal Radioactive Enrichment",
            "fig06_subcrustal_radioactive_enrichment.png",
            fig6_enrichment.create_figure,
        ),
    ]

    for idx, title, filename, fn in single_specs:
        target_path = target_dir / filename
        print(f"\n[{idx}/{total_count}] Generating: {title}...")
        t0 = time.time()
        try:
            fn(png_path=target_path, dpi=dpi)
            dt = time.time() - t0
            size_kb = target_path.stat().st_size / 1024.0
            print(f"      ✓ Saved to {filename} ({size_kb:.1f} KB in {dt:.2f}s)")
            success_count += 1
        except Exception as exc:
            print(f"      ✗ FAILED to generate {filename}: {exc}")

    total_time = time.time() - total_start
    print("\n" + "=" * 76)
    print(f" Pipeline Complete: {success_count}/{total_count} figures generated in {total_time:.2f}s.")
    print("=" * 76)
    return success_count == total_count


if __name__ == "__main__":
    cli_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    custom_out = cli_args[0] if cli_args else None
    sys.exit(0 if generate_all(custom_out) else 1)
