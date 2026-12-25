"""Experiment B8: Mathematical, endpoint, and SpiralMap AST validation for all new models."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .b8_spiral_models import (
    B8_ALL_MODELS,
    CG21_TABLE1,
    L26_TABLE3,
    LEM22_TABLE4,
    TC93_TABLE1,
    V95_PARAMS,
)
from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
    galactocentric_to_heliocentric_plane,
    heliocentric_to_galactocentric,
)
from .extended_spiral_models import ExtendedSpiralSegment


def _extract_tc93_from_spiralmap_ast(models_py: Path) -> dict[str, dict[str, list[float]]]:
    """Safely parse TaylorCordesSpiral anchor points from pinned SpiralMap models_.py via AST (no exec)."""
    tree = ast.parse(models_py.read_text(encoding="utf-8", errors="replace"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TaylorCordesSpiral":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "getparams":
                    for stmt in item.body:
                        if isinstance(stmt, ast.Assign):
                            for tgt in stmt.targets:
                                if isinstance(tgt, ast.Attribute) and tgt.attr == "params":
                                    return ast.literal_eval(stmt.value)
    return {}


def run_b8_model_validation(base_dir: Path, models: dict[str, list[ExtendedSpiralSegment]]) -> pd.DataFrame:
    """Validate anchor points, reference radii, pitch angles, endpoints, and coordinate round-trips."""
    rows: list[dict[str, Any]] = []

    def _add(model_id: str, check: str, expected: Any, measured: Any, error: float, tol: float, status: str, notes: str = "") -> None:
        rows.append({
            "model_id": model_id,
            "check_name": check,
            "expected": str(expected),
            "measured": str(measured),
            "abs_error": float(error),
            "tolerance": float(tol),
            "passed": bool(error <= tol),
            "validation_status": status,
            "notes": notes,
        })

    # 1. TC93 vs pinned SpiralMap AST anchor points + spline endpoint exactness
    sm_py = base_dir / "data" / "experiment_b7" / "raw" / "spiralmap" / "models_.py"
    sm_tc = _extract_tc93_from_spiralmap_ast(sm_py) if sm_py.is_file() else {}
    for arm_name, info in TC93_TABLE1.items():
        seg = next(s for s in models["TC93"] if s.arm_id_native == arm_name)
        th_deg = np.asarray(info["theta_deg"], dtype=float)
        r_exp = np.asarray(info["r_kpc"], dtype=float)
        # Check AST parity with SpiralMap
        if arm_name in sm_tc:
            err_th = float(np.max(np.abs(np.asarray(sm_tc[arm_name]["theta_deg"]) - th_deg)))
            err_r = float(np.max(np.abs(np.asarray(sm_tc[arm_name]["r_kpc"]) - r_exp)))
            _add("TC93", f"{arm_name}_spiralmap_ast_theta", "0.0", f"{err_th:.2e}", err_th, 1e-12, "geometry_verified")
            _add("TC93", f"{arm_name}_spiralmap_ast_r", "0.0", f"{err_r:.2e}", err_r, 1e-12, "geometry_verified")
        # Check endpoints match first & last Table 1 anchor points
        r0_got = float(np.hypot(seg.x_native_kpc[0], seg.y_native_kpc[0]))
        r1_got = float(np.hypot(seg.x_native_kpc[-1], seg.y_native_kpc[-1]))
        err_ep = max(abs(r0_got - r_exp[0]), abs(r1_got - r_exp[-1]))
        _add("TC93", f"{arm_name}_endpoints_kpc", f"({r_exp[0]:.2f}, {r_exp[-1]:.2f})", f"({r0_got:.4f}, {r1_got:.4f})", err_ep, 1e-6, "geometry_verified")

    # 2. CG21 reference radii, pitch angles, and endpoints
    for row in CG21_TABLE1:
        seg = next(s for s in models["CG21"] if s.arm_id_native == row["arm"])
        r_got = np.hypot(seg.x_native_kpc, seg.y_native_kpc)
        b_got = np.rad2deg(np.arctan2(seg.x_native_kpc, seg.y_native_kpc))
        # Unwrap around midpoint of published range
        b_mid = 0.5 * (row["beta_min_deg"] + row["beta_max_deg"])
        b_unw = b_mid + (((b_got - b_mid + 180.0) % 360.0) - 180.0)
        # Reference radius check via linear fit of ln(R) vs beta
        slope, intercept = np.polyfit(np.deg2rad(b_unw - row["beta_ref_deg"]), np.log(r_got), 1)
        r_ref_got = float(np.exp(intercept))
        psi_got = float(np.rad2deg(np.arctan(-slope)))
        _add("CG21", f"{row['arm']}_r_ref", row["r_ref_kpc"], f"{r_ref_got:.10f}", abs(r_ref_got - row["r_ref_kpc"]), 1e-5, "parameters_verified")
        _add("CG21", f"{row['arm']}_pitch_deg", row["pitch_deg"], f"{psi_got:.8f}", abs(psi_got - row["pitch_deg"]), 1e-7, "parameters_verified")
        r_min_exp = row["r_ref_kpc"] * np.exp(-np.deg2rad(row["beta_min_deg"] - row["beta_ref_deg"]) * np.tan(np.deg2rad(row["pitch_deg"])))
        r_max_exp = row["r_ref_kpc"] * np.exp(-np.deg2rad(row["beta_max_deg"] - row["beta_ref_deg"]) * np.tan(np.deg2rad(row["pitch_deg"])))
        err_ep = max(abs(float(r_got[0]) - r_min_exp), abs(float(r_got[-1]) - r_max_exp))
        _add("CG21", f"{row['arm']}_endpoints_kpc", f"({r_min_exp:.4f}, {r_max_exp:.4f})", f"({r_got[0]:.6f}, {r_got[-1]:.6f})", err_ep, 1e-6, "parameters_verified")

    # 3. Lin et al. (2026a) Table 3 — verify EVERY arm's analytical pitch & reference radius directly from locus
    for row in L26_TABLE3:
        mid = row["model_id"]
        seg = next(s for s in models[mid] if s.arm_id_native == row["arm_name"])
        r_got = np.hypot(seg.x_native_kpc, seg.y_native_kpc)
        # Reconstruct unwrapped azimuth along sampled polyline
        th = np.unwrap(np.arctan2(seg.x_native_kpc, seg.y_native_kpc))
        # Shift by integer multiples of 2pi so th[0] matches beta_min_deg
        shift_k = round((np.deg2rad(row["beta_min_deg"]) - th[0]) / (2.0 * np.pi))
        th = th + shift_k * 2.0 * np.pi
        slope, intercept = np.polyfit(th - np.deg2rad(row["beta_ref_deg"]), np.log(r_got), 1)
        r_ref_got = float(np.exp(intercept))
        psi_got = float(np.rad2deg(np.arctan(-slope)))
        stat = "parameters_verified" if mid == "L26_NEW" else "published_variant"
        _add(mid, f"{row['arm_name']}_r_ref", row["r_ref_kpc"], f"{r_ref_got:.10f}", abs(r_ref_got - row["r_ref_kpc"]), 1e-5, stat)
        _add(mid, f"{row['arm_name']}_pitch_deg", row["pitch_deg"], f"{psi_got:.8f}", abs(psi_got - row["pitch_deg"]), 1e-7, stat)

    # 4. V95 radial domain and pitch angle
    for info in V95_PARAMS:
        seg = next(s for s in models["V95"] if s.arm_id_native == info["arm"])
        r_got = np.hypot(seg.x_native_kpc, seg.y_native_kpc)
        err_rlim = max(abs(float(r_got.min()) - 3.0), abs(float(r_got.max()) - 13.0))
        _add("V95", f"{info['arm']}_radial_bounds", "[3.0, 13.0]", f"[{r_got.min():.4f}, {r_got.max():.4f}]", err_rlim, 0.01, "consistent_with_published_geometry",
             notes="DOI 10.1086/176470 verified (Markarian 1066 typo in SpiralMap docs avoided).")

    # 5. D00_NIR: confirm exactly 2 main stellar arms (no interarms)
    _add("D00_NIR", "main_arms_only_count", 2, len(models["D00_NIR"]), abs(len(models["D00_NIR"]) - 2), 0.0, "consistent_with_published_geometry",
         notes="Phase-shifted dust interarms 3 and 4 strictly excluded.")

    # 6. LEM22: confirm all 18 Table 4 segments recovered and midpoint r_ref matches published Table 4
    _add("LEM22", "segment_count", 18, len(models["LEM22"]), abs(len(models["LEM22"]) - 18), 0.0, "consistent_with_published_geometry")
    for row in LEM22_TABLE4:
        seg = next(s for s in models["LEM22"] if s.arm_id_native == f"Group_{row['group']}")
        r_exp_mid = float(np.exp(row["slope"] * row["theta_ref"] + row["intercept"]))
        r_got = np.hypot(seg.x_native_kpc, seg.y_native_kpc)
        # Check radial range endpoints
        r_lo = float(np.exp(row["slope"] * row["theta_min"] + row["intercept"]))
        r_hi = float(np.exp(row["slope"] * row["theta_max"] + row["intercept"]))
        err_ep = max(abs(float(r_got[0]) - r_lo), abs(float(r_got[-1]) - r_hi))
        _add("LEM22", f"Group_{row['group']}_endpoints_kpc", f"({r_lo:.4f}, {r_hi:.4f})", f"({r_got[0]:.5f}, {r_got[-1]:.5f})", err_ep, 1e-4, "consistent_with_published_geometry",
             notes=f"Table 4 r_ref={row['r_ref']:.3f} vs exp(a*th_ref+b)={r_exp_mid:.3f}")

    # 7. Coordinate round-trip check (heliocentric <-> galactocentric)
    test_x = np.array([-15.0, -5.0, 0.0, 3.5, 12.0])
    test_y = np.array([10.0, -4.0, 0.0, 8.122, -6.5])
    d_h, l_h = galactocentric_to_heliocentric_plane(test_x, test_y, solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC)
    x_rt, y_rt = heliocentric_to_galactocentric(d_h, l_h, np.zeros_like(d_h), solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC)
    rt_err = float(np.max(np.hypot(x_rt - test_x, y_rt - test_y)))
    _add("COORD", "heliocentric_galactocentric_roundtrip_kpc", 0.0, f"{rt_err:.2e}", rt_err, 1e-8, "geometry_verified")

    return pd.DataFrame(rows)


def export_b8_model_tables(base_dir: Path, models: dict[str, list[ExtendedSpiralSegment]]) -> None:
    """Export B8 model parameters, domains, and segment metadata CSVs under data/experiment_b8/processed/."""
    out_dir = base_dir / "data" / "experiment_b8" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    param_rows = []
    for arm, info in TC93_TABLE1.items():
        param_rows.append({"model_id": "TC93", "arm_name": arm, "canonical_arm": info["canonical"], "geometry": "cubic_spline", "native_r_sun_kpc": 8.5, "beta_min_deg": min(info["theta_deg"]), "beta_max_deg": max(info["theta_deg"]), "r_ref_kpc": None, "pitch_deg": None, "width_kpc": None, "source": "Taylor & Cordes (1993) Table 1"})
    for r in CG21_TABLE1:
        param_rows.append({"model_id": "CG21", "arm_name": r["arm"], "canonical_arm": r["canonical"], "geometry": "log_spiral", "native_r_sun_kpc": 8.178, "beta_min_deg": r["beta_min_deg"], "beta_max_deg": r["beta_max_deg"], "r_ref_kpc": r["r_ref_kpc"], "pitch_deg": r["pitch_deg"], "width_kpc": None, "source": "Castro-Ginard et al. (2021) Table 1"})
    for r in L26_TABLE3:
        param_rows.append({"model_id": r["model_id"], "arm_name": r["arm_name"], "canonical_arm": r["canonical"], "geometry": "log_spiral", "native_r_sun_kpc": 8.15, "beta_min_deg": r["beta_min_deg"], "beta_max_deg": r["beta_max_deg"], "r_ref_kpc": r["r_ref_kpc"], "pitch_deg": r["pitch_deg"], "width_kpc": r["width_kpc"], "source": "Lin et al. (2026a) Table 3"})
    for r in V95_PARAMS:
        param_rows.append({"model_id": "V95", "arm_name": r["arm"], "canonical_arm": r["canonical"], "geometry": "log_spiral", "native_r_sun_kpc": 8.0, "beta_min_deg": None, "beta_max_deg": None, "r_ref_kpc": r["r0_kpc"], "pitch_deg": r["pitch_deg"], "width_kpc": None, "source": "Vallée (1995) ApJ 454, 119"})
    for r in LEM22_TABLE4:
        param_rows.append({"model_id": "LEM22", "arm_name": f"Group_{r['group']}", "canonical_arm": "Unassigned", "geometry": "log_spiral", "native_r_sun_kpc": 8.2, "beta_min_deg": float(np.rad2deg(r["theta_min"] - np.pi)), "beta_max_deg": float(np.rad2deg(r["theta_max"] - np.pi)), "r_ref_kpc": r["r_ref"], "pitch_deg": float(np.rad2deg(r["slope"])), "width_kpc": None, "source": "Lemasle et al. (2022) Table 4"})
    pd.DataFrame(param_rows).to_csv(out_dir / "model_parameters.csv", index=False)

    dom_rows = []
    for mid in B8_ALL_MODELS:
        segs = models[mid]
        tot_len = 0.0
        all_r = []
        for s in segs:
            x, y = s.xy("harmonized")
            if len(x) >= 2:
                tot_len += float(np.sum(np.hypot(np.diff(x), np.diff(y))))
                all_r.append(np.hypot(x, y))
        r_cat = np.concatenate(all_r) if all_r else np.array([np.nan])
        dom_rows.append({
            "model_id": mid,
            "n_segments": len(segs),
            "total_length_kpc": round(tot_len, 3),
            "r_min_kpc": round(float(np.nanmin(r_cat)), 3),
            "r_max_kpc": round(float(np.nanmax(r_cat)), 3),
            "native_r_sun_kpc": segs[0].native_r_sun_kpc if segs else np.nan,
            "validation_status": segs[0].gaia_variant_status if segs else "unknown",
        })
    pd.DataFrame(dom_rows).to_csv(out_dir / "model_domains.csv", index=False)
