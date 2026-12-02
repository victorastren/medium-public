#!/usr/bin/env python3
"""
Master runner script to generate all 12 publication figures for:
"Fisher information and parameter uncertainty in nonlinear models"

Can be run directly from any directory:
    python3 code/generate_all_figures.py
or with a custom output directory:
    python3 code/generate_all_figures.py /path/to/output_dir
"""

import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_IMAGES_DIR = PROJECT_DIR / "images"
DATA_DIR = PROJECT_DIR / "data"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _load_code_module(module_name: str) -> Any:
    """Import a sibling figure-generation module cleanly across runners and IDEs."""
    return importlib.import_module(module_name)


fig1_data = _load_code_module("generate_subscriber_growth_data")
fig2_props = _load_code_module("generate_logistic_growth_model_properties")
fig3_gof = _load_code_module("generate_logistic_growth_model_goodness_of_fit")
fig4_sim = _load_code_module("generate_logistic_growth_model_similar_fits_different_predictions")
fig5_deg = _load_code_module("generate_model_sensitivity_parameter_degeneracy")
fig6_ell = _load_code_module("generate_parameter_uncertainty_confidence_ellipses")
fig7_jac = _load_code_module("generate_logistic_growth_model_jacobian_matrix")
fig8_fish = _load_code_module("generate_logistic_growth_model_fisher_information")
ext_figs = _load_code_module("generate_extended_observations_figures")


def generate_all(output_dir=None):
    if output_dir is None:
        output_dir = DEFAULT_IMAGES_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print(" Fisher Information & Parameter Uncertainty - Figure Generation Pipeline")
    print(f" Target Directory: {output_dir}")
    print("=" * 74)

    standalone = [
        ("1. Subscriber Growth Dataset (Q1 2020-Q4 2021)", "subscriber_growth_2020_2021.png", fig1_data.create_figure),
        ("2. Properties of the Logistic Growth Model", "logistic_growth_model_properties.png", fig2_props.create_figure),
        ("3. Goodness of Fit of the Logistic Growth Model", "logistic_growth_model_goodness_of_fit.png", fig3_gof.create_figure),
        ("4. Similar Fits, Different Predictions", "logistic_growth_model_similar_fits_different_predictions.png", fig4_sim.create_figure),
        ("5. Model Sensitivity and Parameter Degeneracy", "model_sensitivity_parameter_degeneracy.png", fig5_deg.create_figure),
        ("6. Geometry of Parameter Uncertainty", "parameter_uncertainty_confidence_ellipses.png", fig6_ell.create_figure),
        ("7. Scaled Jacobian Matrix", "logistic_growth_model_jacobian_matrix.png", fig7_jac.create_figure),
        ("8. Fisher Information and Parameter Sensitivity", "logistic_growth_model_fisher_information.png", fig8_fish.create_figure),
    ]

    total_start = time.time()
    success_count = 0
    total_count = 12

    for idx, (title, filename, fn) in enumerate(standalone, start=1):
        target_path = output_dir / filename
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

    # Figures 9-12 from the precomputed extended-observation dataset
    payload = json.loads(ext_figs.DETAILED_JSON_PATH.read_text(encoding="utf-8"))

    extended_specs = [
        ("9. Evolution of Parameter Identifiability", "extended_observations_parameter_identifiability.png", "FIG_PUB_9_PATH", ext_figs.plot_figure_9_parameter_identifiability),
        ("10. Evolution of Parameter Confidence Regions", "extended_observations_pairwise_ellipses.png", "FIG_PUB_10_PATH", ext_figs.plot_figure_10_pairwise_ellipses),
        ("11. Evolution of Forecasts and Uncertainties", "extended_observations_forecast_evolution.png", "FIG_PUB_11_PATH", ext_figs.plot_figure_11_forecast_evolution),
        ("12. Comparison with 2026 Observations", "extended_observations_2026_comparison.png", "FIG_PUB_12_PATH", ext_figs.plot_figure_12_2026_comparison),
    ]

    for idx, (title, filename, attr_name, plot_fn) in enumerate(extended_specs, start=9):
        target_path = output_dir / filename
        print(f"\n[{idx}/{total_count}] Generating: {title}...")
        t0 = time.time()
        try:
            with mock.patch.object(ext_figs, attr_name, target_path):
                plot_fn(payload)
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    custom_dir = args[0] if args else None
    sys.exit(0 if generate_all(custom_dir) else 1)

