"""Master orchestrator executing all Phase 3 (Subphases 3A-3D) and Phase 3E numerical experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.phase3_accessibility import run_p3_5
from experiments.phase3_asymmetric_models import run_p3_1
from experiments.phase3_critical_thresholds import run_p3_2
from experiments.phase3_global_validation import run_p3_9
from experiments.phase3_kinematic_vs_dynamic import run_p3e
from experiments.phase3_maneuverability import run_p3_7
from experiments.phase3_model_comparison import run_p3_4
from experiments.phase3_navigation_regimes import run_p3_3
from experiments.phase3_uncertainty import run_p3_6
from experiments.phase3_vortical_flows import run_p3_8
from river_crossing.phase3.animations import export_phase3_animation_datasets
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute the complete Phase 3 and Phase 3E river-crossing experiment pipeline."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument(
        "--mode",
        type=str,
        default="standard",
        choices=["quick", "standard", "extended"],
        help="Computational workload mode (quick, standard, extended).",
    )
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    repo = Phase2BRepository(cfg)

    t0 = time.perf_counter()
    steps = [
        ("P3-1 Asymmetric Beta Models", lambda: run_p3_1(cfg, repo)),
        ("P3-2 Critical Thresholds & Fig P3-1", lambda: run_p3_2(cfg, repo)),
        ("P3-3 Empirical Regimes & Fig P3-2", lambda: run_p3_3(cfg, repo)),
        ("P3-4 Analytical vs Empirical & Fig P3-3", lambda: run_p3_4(cfg, repo)),
        ("P3-5 Near-Bank Accessibility & Fig P3-4", lambda: run_p3_5(cfg, repo)),
        ("P3-6 Uncertainty Propagation & Fig P3-5", lambda: run_p3_6(cfg, repo)),
        ("P3-7 Maneuverability & Fig P3-6", lambda: run_p3_7(cfg, repo)),
        ("P3-8 Vortical 2D Navigation & Fig P3-7", lambda: run_p3_8(cfg, repo)),
        ("P3-9/10 Global Validation & Fig P3-8", lambda: run_p3_9(cfg, repo)),
        ("P3E Kinematic vs Dynamic Boat & Fig P3-9", lambda: run_p3e(cfg, repo)),
        ("Animations A1..A4 Synchronized Export", lambda: export_phase3_animation_datasets(cfg, repo)),
    ]

    for label, fn in steps:
        ts = time.perf_counter()
        fn()
        print(f"  [OK] {label} ({time.perf_counter() - ts:.1f} s)")

    meta_path = write_phase3_execution_metadata(
        cfg,
        executed_tasks=["A1_A4_synchronized_animations"],
        extra_diagnostics={"total_pipeline_wall_time_s": round(time.perf_counter() - t0, 2)},
    )
    print(f"Phase 3 + 3E ({mode}) complete in {time.perf_counter() - t0:.1f} s. Metadata: {meta_path}")


if __name__ == "__main__":
    main()

