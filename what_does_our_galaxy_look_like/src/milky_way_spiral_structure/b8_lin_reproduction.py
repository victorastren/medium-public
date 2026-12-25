"""Experiment B8: Reproduction of Lin et al. (2026a) Table 1 metrics (Equations A1–A7).

Implements:
  - Minimum point-to-segment distance d_i (exact projection onto finite segments)
  - Normalized distance delta_i = d_i / sqrt(sigma_i^2 + w_j^2) (Eq. A2)
  - chi2_norm = mean(delta_i^2), f_1sigma, f_2sigma, f_3sigma (Eqs. A3–A4)
  - Supported-arm fraction f_sup within R_GC <= 15 kpc and R_sup = 0.5 kpc (Eqs. A5–A6)
  - Combined descriptive score S = med(delta_i) + lambda * (1 - f_sup) (Eq. A7)

Documents the published Table 1 vs. prose inconsistency for R19 f_sup (0.48 vs. 0.44)
without adjusting any calculation to force agreement.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .extended_model_comparison import compute_point_to_model_distances
from .extended_spiral_models import ExtendedSpiralSegment


def published_lin_benchmarks() -> pd.DataFrame:
    """Verbatim Table 1 values from Lin et al. (2026a) draft_en_v10.tex (with prose discrepancy noted)."""
    rows = [
        # sample, model_id, d_med_kpc, delta_med, chi2_norm, f1, f2, f3, f_sup_table1, f_sup_prose, score_S, notes
        ("all", "R19", 0.46, 0.9, 2.4, 0.58, 0.90, 0.95, 0.48, 0.44, 1.4, "PROSE INCONSISTENCY: Table 1 gives f_sup=0.48, Sec 3.1 text gives 0.44"),
        ("all", "X23", 0.47, 1.0, 2.7, 0.50, 0.83, 0.95, 0.64, 0.64, 1.3, ""),
        ("all", "L26_NEW", 0.42, 0.9, 3.2, 0.58, 0.89, 0.93, 0.66, None, 1.2, ""),
        ("A_20_60", "R19", 0.42, 0.8, 2.1, 0.61, 0.88, 0.96, 0.28, None, 1.5, "Subsample A (301 stars, 20-60 Myr)"),
        ("A_20_60", "X23", 0.44, 0.9, 2.3, 0.54, 0.86, 0.96, 0.43, None, 1.5, "Subsample A (301 stars, 20-60 Myr)"),
        ("A_20_60", "L26_NEW", 0.34, 0.7, 2.2, 0.68, 0.92, 0.95, 0.46, None, 1.2, "Subsample A (in-sample calibration)"),
        ("B_60_100", "R19", 0.48, 0.9, 2.6, 0.57, 0.90, 0.95, 0.38, None, 1.5, "Subsample B (684 stars, 60-100 Myr)"),
        ("B_60_100", "X23", 0.50, 1.0, 2.9, 0.48, 0.82, 0.95, 0.54, None, 1.5, "Subsample B (684 stars, 60-100 Myr)"),
        ("B_60_100", "L26_NEW", 0.44, 0.9, 3.6, 0.54, 0.87, 0.93, 0.57, None, 1.4, "Subsample B (684 stars, 60-100 Myr)"),
    ]
    return pd.DataFrame(rows, columns=[
        "sample_key", "model_id", "pub_d_med_kpc", "pub_delta_med", "pub_chi2_norm",
        "pub_f1sigma", "pub_f2sigma", "pub_f3sigma", "pub_f_sup_table1", "pub_f_sup_prose",
        "pub_score_S", "notes",
    ])


def compute_supported_arm_fraction(
    star_x: np.ndarray,
    star_y: np.ndarray,
    segments: list[ExtendedSpiralSegment],
    *,
    frame_mode: str = "harmonized",
    r_gc_max_kpc: float | None = 15.0,
    r_sup_kpc: float = 0.5,
    arc_step_kpc: float = 0.05,
) -> dict[str, float]:
    """Compute supported-arm fraction f_sup = (length within r_sup of any star) / (total eligible length).

    Uses uniform arc-length resampling along each segment truncated to R_GC <= r_gc_max_kpc.
    """
    valid = np.isfinite(star_x) & np.isfinite(star_y)
    pts_stars = np.column_stack([star_x[valid], star_y[valid]])
    if len(pts_stars) == 0 or not segments:
        return {"f_sup": np.nan, "total_length_kpc": 0.0, "supported_length_kpc": 0.0, "n_samples": 0}

    tree = cKDTree(pts_stars)
    total_len = 0.0
    sup_len = 0.0
    n_pts = 0

    for seg in segments:
        x, y = seg.xy(frame_mode)
        if len(x) < 2:
            continue
        ds = np.hypot(np.diff(x), np.diff(y))
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        L = float(cum[-1])
        if L <= 0.0:
            continue
        # Sample midpoints of uniform arc-length bins
        n_bin = max(1, int(np.ceil(L / arc_step_kpc)))
        bin_w = L / n_bin
        s_mid = (np.arange(n_bin) + 0.5) * bin_w
        xm = np.interp(s_mid, cum, x)
        ym = np.interp(s_mid, cum, y)
        if r_gc_max_kpc is not None:
            keep = np.hypot(xm, ym) <= r_gc_max_kpc
            xm, ym = xm[keep], ym[keep]
        if len(xm) == 0:
            continue
        dists, _ = tree.query(np.column_stack([xm, ym]), k=1)
        total_len += len(xm) * bin_w
        sup_len += float(np.sum(dists <= r_sup_kpc)) * bin_w
        n_pts += len(xm)

    f_sup = (sup_len / total_len) if total_len > 0.0 else np.nan
    return {
        "f_sup": float(f_sup),
        "total_length_kpc": float(total_len),
        "supported_length_kpc": float(sup_len),
        "n_samples": int(n_pts),
    }


def _arm_width_lookup(model_id: str, seg: ExtendedSpiralSegment, width_map: dict[tuple[str, str], float]) -> float | None:
    """Return published arm width in kpc if available, else None (never fabricate!)."""
    w = width_map.get((model_id, seg.arm_id_native))
    if w is not None:
        return w
    return width_map.get((model_id, seg.arm_id_canonical))


def build_published_width_map(base_dir) -> dict[tuple[str, str], float]:
    """Load strictly published arm widths for R19, X23, and L26 models."""
    from .b8_spiral_models import L26_TABLE3
    wmap: dict[tuple[str, str], float] = {}
    for mid, fn in (("R19", "reid_2019.csv"), ("X23", "xu_2023_maser.csv"), ("X23", "xu_2023_ob2.csv")):
        p = base_dir / "data" / "models" / fn
        if not p.is_file():
            continue
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            if pd.notna(r.get("width_kpc")):
                wmap.setdefault((mid, str(r["arm_name"])), float(r["width_kpc"]))
                if pd.notna(r.get("canonical_arm")):
                    wmap.setdefault((mid, str(r["canonical_arm"])), float(r["width_kpc"]))
    for r in L26_TABLE3:
        wmap[(r["model_id"], r["arm_name"])] = float(r["width_kpc"])
    return wmap


def evaluate_lin_metrics_for_sample(
    star_x: np.ndarray,
    star_y: np.ndarray,
    sigma_pos_kpc: np.ndarray,
    model_id: str,
    segments: list[ExtendedSpiralSegment],
    width_map: dict[tuple[str, str], float],
    *,
    frame_mode: str = "native",
    r_gc_max_kpc: float | None = 15.0,
    r_sup_kpc: float = 0.5,
    lam: float = 1.0,
    exclude_r_lt_3: bool = False,
) -> dict[str, Any]:
    """Evaluate Lin et al. (2026a) Appendix A metrics (d_i, delta_i, chi2_norm, f_nsigma, f_sup, S)."""
    valid = np.isfinite(star_x) & np.isfinite(star_y)
    if exclude_r_lt_3:
        valid &= (np.hypot(star_x, star_y) >= 3.0)
    px, py = star_x[valid], star_y[valid]
    sig = np.where(np.isfinite(sigma_pos_kpc[valid]), sigma_pos_kpc[valid], 0.0)

    res = compute_point_to_model_distances(px, py, segments, frame_mode=frame_mode, return_details=True)
    d = res["distance_kpc"]
    seg_names = res["nearest_arm_native"]
    seg_canons = res["nearest_arm_canonical"]

    # Map nearest arm width (None if model lacks published widths)
    w_arr = np.full(len(d), np.nan)
    has_all_w = True
    for i, (nm, cn) in enumerate(zip(seg_names, seg_canons)):
        w = width_map.get((model_id, str(nm)))
        if w is None:
            w = width_map.get((model_id, str(cn)))
        if w is None:
            has_all_w = False
        else:
            w_arr[i] = w

    sup = compute_supported_arm_fraction(
        px, py, segments,
        frame_mode=frame_mode,
        r_gc_max_kpc=r_gc_max_kpc,
        r_sup_kpc=r_sup_kpc,
    )

    out: dict[str, Any] = {
        "n_stars": int(len(px)),
        "d_med_kpc": float(np.median(d)),
        "d_mean_kpc": float(np.mean(d)),
        "d_rms_kpc": float(np.sqrt(np.mean(d ** 2))),
        "d_p16_kpc": float(np.percentile(d, 16.0)),
        "d_p84_kpc": float(np.percentile(d, 84.0)),
        "f_sup": sup["f_sup"],
        "eligible_length_kpc": sup["total_length_kpc"],
        "supported_length_kpc": sup["supported_length_kpc"],
        "has_published_widths": has_all_w,
    }
    if has_all_w and np.all(np.isfinite(w_arr)):
        delta = d / np.sqrt(sig ** 2 + w_arr ** 2)
        out["delta_med"] = float(np.median(delta))
        out["chi2_norm"] = float(np.mean(delta ** 2))
        out["f1sigma"] = float(np.mean(delta <= 1.0))
        out["f2sigma"] = float(np.mean(delta <= 2.0))
        out["f3sigma"] = float(np.mean(delta <= 3.0))
        out["score_S"] = float(out["delta_med"] + lam * (1.0 - out["f_sup"]))
    else:
        out["delta_med"] = np.nan
        out["chi2_norm"] = np.nan
        out["f1sigma"] = np.nan
        out["f2sigma"] = np.nan
        out["f3sigma"] = np.nan
        out["score_S"] = np.nan
    return out


def select_lin_major_segments(model_id: str, segments: list[ExtendedSpiralSegment]) -> list[ExtendedSpiralSegment]:
    """Select major spiral arms matching Lin et al. (2026a) Sec 3.1 (R19: 5 major, X23: 7 major, L26: 7)."""
    if model_id == "R19":
        # Primary fitted segments of R19's 5 major arms (excludes 3-kpc, spurs, & proposed connections)
        keep = {"Scutum-Centaurus", "Norma", "Perseus", "Local", "Sagittarius-Carina"}
        # Wait: use published_full fitted segments excluding 3-kpc
        return [s for s in segments if s.constraint_status in {"primary_fit", "supplementary_fit", "weakly_constrained_fit"} and s.arm_id_canonical in keep]
    if model_id == "X23":
        keep = {"Outer", "Perseus", "Local", "Sagittarius-Carina", "Norma", "Scutum-Centaurus"}
        return [s for s in segments if s.constraint_status in {"primary_fit", "supplementary_fit", "weakly_constrained_fit"} and s.arm_id_canonical in keep]
    return [s for s in segments if s.constraint_status == "primary_fit"]
