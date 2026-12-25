"""Experiment B9: Unconstrained extraction & digitization of spiral-arm curves from Gaia DR4 Figure 22.

Loads the exact embedded raster extracted from page 20 of arXiv:2612.03531v1
(`data/experiment_b9/raw/gaia_fig22/page20_img-000.png`, 1600x1091 RGB), calibrates all five
polar panels automatically, segments arm centerlines using exact Material-Design RGB colors
sampled from the Figure 22 legend + connected-component filtering, and tracks each curve
without imposing any logarithmic or analytical spiral prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.signal import savgol_filter

from .b9_independent_models import COMMON_R_SUN_KPC, IndependentArmSegment

# Exact Material Design RGB colors verified directly on the Figure 22 legend strokes
FIG22_ARM_RGB: dict[str, tuple[int, int, int]] = {
    "Norma": (156, 39, 176),
    "Scutum-Centaurus": (255, 152, 0),
    "Sagittarius-Carina": (76, 175, 80),
    "Local": (158, 158, 158),
    "Perseus": (33, 150, 243),
    "Outer": (244, 67, 54),
    "OSC": (121, 85, 72),
}

FIG22_CANONICAL_MAP: dict[str, str] = {
    "Norma": "Norma",
    "Scutum-Centaurus": "Scutum-Centaurus",
    "Sagittarius-Carina": "Sagittarius-Carina",
    "Local": "Local",
    "Perseus": "Perseus",
    "Outer": "Outer",
    "OSC": "Outer+1 / OSC",
}

# Arms visually present in each of the five Figure 22 panels
FIG22_PANEL_ARMS: dict[str, list[str]] = {
    "L06": ["Sagittarius-Carina", "Local", "Perseus"],
    "HH14_HII": ["Norma", "Scutum-Centaurus", "Sagittarius-Carina", "Perseus", "Outer", "OSC"],
    "HH14_MULTI": ["Norma", "Scutum-Centaurus", "Sagittarius-Carina", "Perseus", "Outer", "OSC"],
    "S24": ["Perseus", "Outer", "OSC"],
    "D25": ["Scutum-Centaurus", "Sagittarius-Carina", "Local", "Perseus"],
}

# Approximate bounding boxes (y0, y1, x0, x1) for each of the 5 panels in the 1600x1091 image
FIG22_PANEL_BOXES: dict[str, tuple[int, int, int, int]] = {
    "L06": (0, 540, 0, 530),
    "HH14_HII": (0, 540, 530, 1065),
    "HH14_MULTI": (0, 540, 1065, 1600),
    "S24": (540, 1091, 530, 1065),
    "D25": (540, 1091, 1065, 1600),
}


def calibrate_fig22_panels(img_rgb: np.ndarray) -> dict[str, dict[str, float]]:
    """Detect Galactic center (+), Sun (star), and 20 kpc outer circle for all five Figure 22 panels."""
    cal: dict[str, dict[str, float]] = {}
    for name, (y0, y1, x0, x1) in FIG22_PANEL_BOXES.items():
        sub = img_rgb[y0:y1, x0:x1]
        # Yellow markers: high R & G, low B
        yel = (sub[:, :, 0] > 180) & (sub[:, :, 1] > 170) & (sub[:, :, 2] < 60)
        lbl, n = ndimage.label(yel)
        comps = []
        for k in range(1, n + 1):
            ys, xs = np.where(lbl == k)
            if len(ys) >= 12:
                comps.append((len(ys), float(xs.mean()) + x0, float(ys.mean()) + y0))
        comps.sort(key=lambda t: t[1])
        gc_x, gc_y = comps[0][1], comps[0][2]
        sun_x, sun_y = comps[-1][1], comps[-1][2]

        # Fit circle to dark outer boundary pixels near radius ~208 px
        dark = (sub[:, :, 0] < 60) & (sub[:, :, 1] < 60) & (sub[:, :, 2] < 60)
        dy_g, dx_g = np.where(dark)
        gx, gy = dx_g + x0, dy_g + y0
        rr = np.hypot(gx - gc_x, gy - gc_y)
        m = (rr > 170) & (rr < 245)
        hist, edges = np.histogram(rr[m], bins=np.arange(170, 245.5, 0.5))
        r_est = 0.5 * (edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1])
        ring = (rr >= r_est - 1.5) & (rr <= r_est + 1.5)
        rx, ry = gx[ring], gy[ring]
        A = np.column_stack([2.0 * rx, 2.0 * ry, np.ones_like(rx)])
        sol, *_ = np.linalg.lstsq(A, rx**2 + ry**2, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        rad = float(np.sqrt(sol[2] + cx**2 + cy**2))
        ring_resid_px = float(np.std(np.hypot(rx - cx, ry - cy) - rad))

        kpc_per_px = 20.0 / rad
        sun_r_kpc = float(np.hypot(sun_x - cx, sun_y - cy) * kpc_per_px)
        sun_angle_deg = float(np.rad2deg(np.arctan2(-(sun_y - cy), sun_x - cx)))
        ctr_offset_px = float(np.hypot(gc_x - cx, gc_y - cy))

        cal[name] = {
            "cx": cx,
            "cy": cy,
            "r20_px": rad,
            "kpc_per_px": kpc_per_px,
            "ring_resid_px": ring_resid_px,
            "gc_plus_x": gc_x,
            "gc_plus_y": gc_y,
            "ctr_offset_px": ctr_offset_px,
            "sun_x": sun_x,
            "sun_y": sun_y,
            "sun_r_kpc": sun_r_kpc,
            "sun_angle_deg": sun_angle_deg,
        }
    return cal


def _build_arm_pixel_mask(
    sub_rgb: np.ndarray,
    arm_name: str,
    panel_arms: list[str],
    cx_loc: float,
    cy_loc: float,
    r20_px: float,
) -> np.ndarray:
    """Segment a single arm's colored pixels inside the 20 kpc circle using legend RGB + connected components."""
    rgb = sub_rgb.astype(np.float32)
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx_loc, yy - cy_loc)
    inside = (rr >= 10.0) & (rr <= r20_px - 1.5)

    tgt = np.array(FIG22_ARM_RGB[arm_name], dtype=np.float32)
    dist_tgt = np.linalg.norm(rgb - tgt[None, None, :], axis=2)

    # Color threshold tuned cleanly per arm class (neutral gray & brown need stricter chroma/connected-component gating)
    if arm_name == "Local":
        # Pure neutral gray (158, 158, 158) — reject bluish/brownish background!
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        lum = rgb.mean(axis=2)
        mask = inside & (dist_tgt < 34.0) & (chroma < 14.0) & (lum >= 120.0) & (lum <= 192.0)
    elif arm_name == "OSC":
        # Material brown (121, 85, 72) — distinguish from background rust-red dots (which have higher R-B or darker tint)
        mask = inside & (dist_tgt < 38.0) & (rgb[:, :, 0] > rgb[:, :, 1] + 15.0) & (rgb[:, :, 1] >= rgb[:, :, 2] - 4.0) & (rgb[:, :, 0] < 165.0)
    elif arm_name == "Outer":
        # Bright red (244, 67, 54) — much brighter & higher R than background brown dots
        mask = inside & (dist_tgt < 68.0) & (rgb[:, :, 0] > 195.0) & ((rgb[:, :, 0] - rgb[:, :, 1]) > 100.0)
    elif arm_name == "Scutum-Centaurus":
        # Bright orange (255, 152, 0)
        mask = inside & (dist_tgt < 68.0) & (rgb[:, :, 0] > 205.0) & (rgb[:, :, 1] > 105.0) & (rgb[:, :, 2] < 85.0)
    else:
        # Vivid purple (Norma), green (Sag-Car), blue (Perseus) — zero background conflict!
        mask = inside & (dist_tgt < 72.0)

    # Ensure strictly closer to target arm than any competing arm present in this panel
    for other in panel_arms:
        if other == arm_name:
            continue
        oth_rgb = np.array(FIG22_ARM_RGB[other], dtype=np.float32)
        dist_oth = np.linalg.norm(rgb - oth_rgb[None, None, :], axis=2)
        mask &= (dist_tgt < dist_oth - 6.0)

    # Bridge tiny 1-2 px text/dot interruptions with morphological closing ONLY for component labeling
    # Keep original un-dilated mask for exact centroiding!
    closed = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    lbl, n_comp = ndimage.label(closed)
    if n_comp == 0:
        return np.zeros_like(mask, dtype=bool)

    sizes = ndimage.sum(mask, lbl, range(1, n_comp + 1))
    min_sz = 35 if arm_name in {"Local", "OSC"} else 20
    keep_ids = {k + 1 for k, sz in enumerate(sizes) if sz >= min_sz}
    if not keep_ids:
        # Keep largest component if above 10 px
        best = int(np.argmax(sizes)) + 1
        if sizes[best - 1] >= 10:
            keep_ids = {best}
    cleaned = mask & np.isin(lbl, list(keep_ids))
    return cleaned


def _extract_curve_from_mask(
    mask: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    kpc_per_px: float,
    theta_step_deg: float = 1.0,
) -> dict[str, Any]:
    """Extract unconstrained radial centerline r(theta) across unwrapped theta in [180, 540] deg."""
    ys, xs = np.where(mask)
    if len(xs) < 15:
        return {"ok": False, "n_px": int(len(xs))}

    # Polar coordinates matching Gaia Figure 22: 0=right, 90=top, 180=left, 270=bottom
    dx = xs - cx_loc
    dy = -(ys - cy_loc)  # y increases upward in standard polar coords
    r_kpc = np.hypot(dx, dy) * kpc_per_px
    th_deg = np.rad2deg(np.arctan2(dy, dx)) % 360.0
    # Unwrap to [180, 540) so curves starting at 180 deg and winding CCW are strictly monotonic in theta!
    th_unw = np.where(th_deg < 180.0, th_deg + 360.0, th_deg)

    # Bin pixels in 1-deg azimuthal bins; if multiple radial clusters exist in a bin, retain largest/closest-tracked
    bins = np.arange(180.0, 540.0, theta_step_deg)
    cand_theta = []
    cand_r = []
    cand_width = []
    cand_npx = []

    for b0 in bins:
        b1 = b0 + theta_step_deg
        in_b = (th_unw >= b0) & (th_unw < b1)
        if not np.any(in_b):
            continue
        rb = np.sort(r_kpc[in_b])
        # Split radial clusters separated by > 0.7 kpc (handles accidental stray pixel or double crossing)
        splits = np.where(np.diff(rb) > 0.7)[0] + 1
        clusters = np.split(rb, splits)
        # Keep all clusters with >= 2 pixels (or largest if all size 1)
        big = [c for c in clusters if len(c) >= 2] or [max(clusters, key=len)]
        # Store each cluster as candidate
        for c in big:
            cand_theta.append(b0 + 0.5 * theta_step_deg)
            cand_r.append(float(np.median(c)))
            cand_width.append(float(c.max() - c.min()) + kpc_per_px)
            cand_npx.append(len(c))

    if len(cand_theta) < 15:
        return {"ok": False, "n_px": int(len(xs))}

    # Group candidates by bin and track continuous spiral branch (choosing cluster closest to running median)
    by_th: dict[float, list[tuple[float, float, int]]] = {}
    for t, r, w, npix in zip(cand_theta, cand_r, cand_width, cand_npx):
        by_th.setdefault(t, []).append((r, w, npix))

    sorted_ths = sorted(by_th.keys())
    # Detect whether spiral starts near 180 deg and increases in r with theta (true for all trailing spirals)
    # Use longest contiguous chain with |dr| <= 0.75 kpc per step (or <= 0.15 * dtheta + 0.55)
    # Build chains greedily across sorted_ths
    chains: list[list[tuple[float, float, float, int]]] = []
    for t in sorted_ths:
        cands = sorted(by_th[t], key=lambda item: -item[2])  # largest pixel cluster first
        used_chains: set[int] = set()
        for r, w, npix in cands:
            best_ci = None
            best_score = 1e9
            for ci, ch in enumerate(chains):
                if ci in used_chains:
                    continue
                lt, lr, _, _ = ch[-1]
                dt = t - lt
                if dt > 25.0:  # do not bridge huge >25 deg gaps blindly
                    continue
                # Predict radial step gently using recent slope if available
                if len(ch) >= 5:
                    slope = (ch[-1][1] - ch[-5][1]) / max(1e-6, ch[-1][0] - ch[-5][0])
                    slope = float(np.clip(slope, -0.05, 0.25))
                    r_pred = lr + slope * dt
                else:
                    r_pred = lr
                err = abs(r - r_pred)
                tol = 0.65 + 0.08 * dt
                if err <= tol and err < best_score:
                    best_score = err
                    best_ci = ci
            if best_ci is not None:
                chains[best_ci].append((t, r, w, npix))
                used_chains.add(best_ci)
            else:
                chains.append([(t, r, w, npix)])

    # Merge compatible non-overlapping chains that belong to the same spiral (e.g., bridged across a 26-35 deg text label)
    chains.sort(key=lambda ch: ch[0][0])
    # Pick primary chain (longest span in theta / points), and optionally merge a continuation if smooth
    best_chain = max(chains, key=lambda ch: len(ch))
    # Try extending backward or forward with other sizable chains (>= 8 pts) that continue smoothly
    merged = list(best_chain)
    for ch in chains:
        if ch is best_chain or len(ch) < 8:
            continue
        # Check if ch comes strictly after merged
        if ch[0][0] > merged[-1][0] and (ch[0][0] - merged[-1][0]) <= 38.0:
            slope = (merged[-1][1] - merged[max(0, len(merged) - 10)][1]) / max(1.0, merged[-1][0] - merged[max(0, len(merged) - 10)][0])
            r_pred = merged[-1][1] + np.clip(slope, -0.02, 0.22) * (ch[0][0] - merged[-1][0])
            if abs(ch[0][1] - r_pred) <= 1.2:
                merged.extend(ch)
        elif ch[-1][0] < merged[0][0] and (merged[0][0] - ch[-1][0]) <= 38.0:
            slope = (merged[min(len(merged) - 1, 9)][1] - merged[0][1]) / max(1.0, merged[min(len(merged) - 1, 9)][0] - merged[0][0])
            r_pred = merged[0][1] - np.clip(slope, -0.02, 0.22) * (merged[0][0] - ch[-1][0])
            if abs(ch[-1][1] - r_pred) <= 1.2:
                merged = list(ch) + merged

    merged.sort(key=lambda item: item[0])
    th_arr = np.array([m[0] for m in merged], dtype=float)
    r_raw = np.array([m[1] for m in merged], dtype=float)
    w_arr = np.array([m[2] for m in merged], dtype=float)
    n_arr = np.array([m[3] for m in merged], dtype=int)

    # Outlier rejection against rolling median (window=9) — rejects single-bin text-label spikes without imposing spiral shape
    if len(r_raw) >= 11:
        r_med = ndimage.median_filter(r_raw, size=9, mode="nearest")
        keep = np.abs(r_raw - r_med) <= 0.45
        th_arr, r_raw, w_arr, n_arr = th_arr[keep], r_raw[keep], w_arr[keep], n_arr[keep]

    # Mild Savitzky-Golay smooth strictly for estimating empirical scatter & local derivative (raw r_raw preserved too!)
    win = min(21, len(r_raw) if len(r_raw) % 2 == 1 else len(r_raw) - 1)
    if win >= 7:
        r_smooth = savgol_filter(r_raw, window_length=win, polyorder=2)
    else:
        r_smooth = r_raw.copy()

    resid = r_raw - r_smooth
    sigma_jitter = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    med_half_width = 0.5 * float(np.median(w_arr))
    clipped_outer = bool(np.max(r_raw) >= 19.65)

    return {
        "ok": True,
        "theta_unw_deg": th_arr,
        "theta_mod360_deg": th_arr % 360.0,
        "r_raw_kpc": r_raw,
        "r_smooth_kpc": r_smooth,
        "stroke_width_kpc": w_arr,
        "n_px_per_bin": n_arr,
        "n_bins": int(len(th_arr)),
        "n_px_total": int(len(xs)),
        "med_half_width_kpc": med_half_width,
        "sigma_jitter_kpc": sigma_jitter,
        "clipped_at_20kpc": clipped_outer,
    }


def digitize_gaia_figure22(
    base_dir: Path,
    *,
    write_qa_overlay: bool = True,
) -> dict[str, Any]:
    """Calibrate all 5 Figure 22 panels and extract every spiral-arm curve without analytical priors."""
    img_path = base_dir / "data" / "experiment_b9" / "raw" / "gaia_fig22" / "page20_img-000.png"
    img_rgb = np.asarray(Image.open(img_path).convert("RGB"))
    cal = calibrate_fig22_panels(img_rgb)

    curve_rows: list[dict[str, Any]] = []
    unc_rows: list[dict[str, Any]] = []
    segments_by_model: dict[str, list[IndependentArmSegment]] = {}

    for model_id, arms in FIG22_PANEL_ARMS.items():
        y0, y1, x0, x1 = FIG22_PANEL_BOXES[model_id]
        sub = img_rgb[y0:y1, x0:x1]
        c = cal[model_id]
        cx_loc = c["cx"] - x0
        cy_loc = c["cy"] - y0
        r20 = c["r20_px"]
        kpp = c["kpc_per_px"]
        fig22_r_sun = c["sun_r_kpc"]  # Measured directly from Sun star (~8.29 kpc; paper states 8.122 kpc)

        sigma_px = kpp / np.sqrt(12.0)
        sigma_ctr = c["ctr_offset_px"] * kpp
        sigma_scale = c["ring_resid_px"] * kpp

        segs: list[IndependentArmSegment] = []
        for arm_name in arms:
            mask = _build_arm_pixel_mask(sub, arm_name, arms, cx_loc, cy_loc, r20)
            ext = _extract_curve_from_mask(mask, cx_loc, cy_loc, kpp, theta_step_deg=1.0)
            if not ext["ok"]:
                unc_rows.append({
                    "model_id": model_id, "arm_fig22": arm_name, "status": "unresolvable",
                    "n_bins": 0, "theta_min_unw_deg": np.nan, "theta_max_unw_deg": np.nan,
                    "r_min_kpc": np.nan, "r_max_kpc": np.nan, "sigma_total_kpc": np.nan,
                })
                continue

            # Conservative digitization uncertainty budget (quadrature)
            sigma_stroke = 0.35 * ext["med_half_width_kpc"]
            sigma_jitter = max(ext["sigma_jitter_kpc"], 0.02)
            sigma_tot = float(np.sqrt(sigma_px**2 + sigma_ctr**2 + sigma_scale**2 + sigma_stroke**2 + sigma_jitter**2))

            th_unw = ext["theta_unw_deg"]
            th_mod = ext["theta_mod360_deg"]
            r_raw = ext["r_raw_kpc"]
            r_sm = ext["r_smooth_kpc"]

            # Convert Figure 22 polar (r, theta) to article Cartesian: X = -r sin(theta), Y = r cos(theta)
            th_rad = np.deg2rad(th_unw)
            x_art = -r_raw * np.sin(th_rad)
            y_art = r_raw * np.cos(th_rad)

            # Local pitch angle estimated from smoothed ln(r) vs theta (NOT raw pixel diffs!)
            dlnr_dth = np.gradient(np.log(np.clip(r_sm, 0.1, None)), th_rad)
            psi_local = np.rad2deg(np.arctan(dlnr_dth))

            # Linear regression of ln(r) vs theta to test constant-pitch logarithmic hypothesis objectively
            slope, intercept = np.polyfit(th_rad, np.log(r_raw), 1)
            lnr_fit = intercept + slope * th_rad
            ss_res = float(np.sum((np.log(r_raw) - lnr_fit) ** 2))
            ss_tot = float(np.sum((np.log(r_raw) - np.mean(np.log(r_raw))) ** 2))
            r2_log = 1.0 - ss_res / max(1e-12, ss_tot)
            rms_log_kpc = float(np.sqrt(np.mean((r_raw - np.exp(lnr_fit)) ** 2)))
            psi_const_fit = float(np.rad2deg(np.arctan(slope)))
            r_at_0_fit = float(np.exp(intercept + slope * (2.0 * np.pi)))

            for k in range(len(th_unw)):
                curve_rows.append({
                    "model_id": model_id,
                    "arm_fig22": arm_name,
                    "arm_canonical": FIG22_CANONICAL_MAP[arm_name],
                    "theta_unw_deg": round(float(th_unw[k]), 3),
                    "theta_fig22_deg": round(float(th_mod[k]), 3),
                    "r_raw_kpc": round(float(r_raw[k]), 4),
                    "r_smooth_kpc": round(float(r_sm[k]), 4),
                    "x_art_kpc": round(float(x_art[k]), 4),
                    "y_art_kpc": round(float(y_art[k]), 4),
                    "psi_local_deg": round(float(psi_local[k]), 3),
                    "sigma_r_kpc": round(sigma_tot, 4),
                    "n_px_bin": int(ext["n_px_per_bin"][k]),
                })

            unc_rows.append({
                "model_id": model_id,
                "arm_fig22": arm_name,
                "arm_canonical": FIG22_CANONICAL_MAP[arm_name],
                "status": "digitized",
                "n_bins": ext["n_bins"],
                "theta_min_unw_deg": round(float(th_unw.min()), 1),
                "theta_max_unw_deg": round(float(th_unw.max()), 1),
                "r_min_kpc": round(float(r_raw.min()), 3),
                "r_max_kpc": round(float(r_raw.max()), 3),
                "clipped_at_20kpc": ext["clipped_at_20kpc"],
                "sigma_pixel_kpc": round(sigma_px, 4),
                "sigma_center_kpc": round(sigma_ctr, 4),
                "sigma_scale_kpc": round(sigma_scale, 4),
                "sigma_stroke_kpc": round(sigma_stroke, 4),
                "sigma_jitter_kpc": round(sigma_jitter, 4),
                "sigma_total_kpc": round(sigma_tot, 4),
                "const_log_pitch_fit_deg": round(psi_const_fit, 2),
                "const_log_r_at_theta0_kpc": round(r_at_0_fit, 3),
                "const_log_r2": round(r2_log, 6),
                "const_log_rms_kpc": round(rms_log_kpc, 4),
            })

            # Gaia DR4 states R_sun = 8.122 kpc in text; keep native digitized frame as-is (no undocumented rescaling!)
            segs.append(IndependentArmSegment(
                model_id=model_id,
                variant="GAIA_FIG22",
                arm_id_native=arm_name,
                arm_id_canonical=FIG22_CANONICAL_MAP[arm_name],
                segment_id=f"FIG22_{model_id}_{arm_name.replace('-', '_')}",
                constraint_category="fig22_digitized",
                native_r_sun_kpc=COMMON_R_SUN_KPC,
                theta_fig22_deg=th_unw,
                r_native_kpc=r_raw,
                x_art_native_kpc=x_art,
                y_art_native_kpc=y_art,
                x_art_harm_kpc=x_art.copy(),
                y_art_harm_kpc=y_art.copy(),
                pitch_analytic_deg=psi_local,
                source_table="Gaia Collaboration et al. (2026), arXiv:2612.03531v1, Fig. 22 (p. 20), digitized",
                notes=f"Unconstrained digitization (sigma_r={sigma_tot:.3f} kpc); log-spiral R^2={r2_log:.5f}, RMS={rms_log_kpc:.3f} kpc, psi_fit={psi_const_fit:.2f} deg.",
            ))
        segments_by_model[model_id] = segs

    curves_df = pd.DataFrame(curve_rows)
    unc_df = pd.DataFrame(unc_rows)

    if write_qa_overlay:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12.0, 8.2), dpi=150)
        ax.imshow(img_rgb)
        for model_id, segs in segments_by_model.items():
            c = cal[model_id]
            for seg in segs:
                th_r = np.deg2rad(seg.theta_fig22_deg)
                px = c["cx"] + (seg.r_native_kpc / c["kpc_per_px"]) * np.cos(th_r)
                py = c["cy"] - (seg.r_native_kpc / c["kpc_per_px"]) * np.sin(th_r)
                ax.plot(px, py, color="black", lw=0.9, ls="--", alpha=0.85)
        ax.set_axis_off()
        qa_path = base_dir / "data" / "experiment_b9" / "raw" / "gaia_fig22" / "qa_digitization_overlay.png"
        fig.savefig(qa_path, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)

    return {
        "calibration": cal,
        "curves_df": curves_df,
        "uncertainties_df": unc_df,
        "segments_by_model": segments_by_model,
    }

