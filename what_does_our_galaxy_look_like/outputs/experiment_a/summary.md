# Experiment A Summary: Numerical Reconstruction and Comparison of R19, X23, and D25

## 1. Validation Status

All 24 automated unit tests pass (`python3 -m unittest discover -s tests -v`), covering:
- Coordinate transforms and round-trips (polar/Cartesian, heliocentric/Galactocentric, D25 native to common frame).
- Heliocentric-preserving rigid harmonization (`X_c = X_m`, `Y_c = Y_m + R_{sun,c} - R_{sun,m}`) preserving `(l, d)` to machine precision, leaving `R19 <-> X23` strictly invariant, and bounding `R19/X23 <-> D25` shifts by the `127 pc` differential translation.
- Model provenance metadata: D25 distinguishes `n_sources_total = 2857`, `n_sources_fit_sample = 1331`, and `n_sources_arm = None`; X23 `Outer` and `Carina` use `parent_arm_id = "unknown"`; all four R19 Q4 gas-emission tangency priors (`±2 deg`) are recorded in `data/models/model_connections.yaml`.
- Continuity of all R19 kinked logarithmic spirals (`< 1e-8 kpc`).
- Analytical vs. numerical polyline arc length (max relative error `1.27e-7`, well below the `1e-4` threshold).
- All Section A.13.3 endpoint benchmarks (`< 1e-4 kpc`).
- All Section A.10.1 `beta = 0 deg` benchmarks (`< 1e-3 kpc`).
- Exact X23 Perseus–Sagittarius analytical intersection benchmark.
- Tangency root residuals (`< 1e-7 kpc`).
- Stability of nearest-curve distance statistics under sampling refinement (`0.10 -> 0.05 kpc`, shift `< 0.005 kpc`).

Note on external cross-validation: `SpiralMap` is not currently installed in this environment, so direct numerical comparison against `SpiralMap` (`Reid_2019` and `Drimmel_Ceph_2024`) remains an optional follow-up validation check.

## 2. Key Quantitative Findings

### A. R19 and X23 (masers) closely agree where both are fitted
- Geometry-only median nearest-curve distance:
  - `R19 -> X23`: **0.178 kpc** median (`0.370 kpc` RMS, `0.497 kpc` p90, `1.831 kpc` max).
  - `X23 -> R19`: **0.188 kpc** median (`1.037 kpc` RMS, `1.380 kpc` p90, `4.889 kpc` max).
- The higher `X23 -> R19` tail (RMS `1.04 kpc` vs `0.37 kpc`) arises primarily from X23 fitting Sagittarius out to `150 deg` and Perseus out to `160 deg`, beyond R19's upper fitted limits (`97 deg` and `115 deg`).
- Radial separations over overlapping azimuth intervals (`R19 - X23`):
  - Local (`42 deg` overlap): **0.029 kpc** RMS (`-0.029 kpc` mean).
  - Sagittarius-Carina vs Sagittarius (`71 deg` overlap): **0.188 kpc** RMS (`-0.188 kpc` mean).
  - Perseus (`125 deg` overlap): **0.201 kpc** RMS (`+0.131 kpc` mean).
  - Scutum-Centaurus (R19) vs Norma (X23) (`104 deg` overlap): **0.277 kpc** RMS (`+0.266 kpc` mean) — highlighting that the *morphological naming/connectivity* differs even where the inner-arm locus is similar.
  - Norma (R19) vs Norma (X23) (`49 deg` overlap): **0.490 kpc** RMS (`-0.485 kpc` mean).
  - Outer (`86 deg` overlap): **0.370 kpc** RMS (`-0.148 kpc` mean, max `0.848 kpc`).
- **Important qualification**: Xu et al. (2023) compile 204 HMSFR masers, **199 of which were already compiled by Reid et al. (2019)**. Thus, the agreement between R19 and X23 is **not** an independent observational confirmation; rather, it shows that largely the same observations can support different global morphological interpretations.

### B. D25 occupies a largely complementary (nearly disjoint) azimuthal domain
- D25 recommends Table 2 fits over `-90 deg <= beta <= 0 deg` (Q3/Q4 side), whereas R19 and X23 maser fits are overwhelmingly in `beta >= 0 deg` (Q1/Q2 side).
- Consequently, whole-curve geometry-only nearest-curve distances between D25 and the maser models are large (`3.90 to 6.08 kpc` median, `5.32 to 8.76 kpc` RMS) simply because their fitting intervals barely overlap.
- At the shared boundary `beta = 0 deg`, D25's named features remain displaced outward relative to R19/X23:
  - Native (`R_sun` per paper): Local/Orion `9.488 kpc` (D25) vs `8.526 kpc` (R19) and `8.553 kpc` (X23 maser); Perseus `11.822 kpc` (D25) vs `10.070 kpc` (R19) and `10.125 kpc` (X23 maser).
  - Harmonized (`R_sun = 8.122 kpc`, `ΔY = −155 pc` for D25, `−28 pc` for R19/X23): Local/Orion `9.333 kpc` (D25) vs `8.498 kpc` (R19) and `8.525 kpc` (X23 maser); Perseus `11.667 kpc` (D25) vs `10.042 kpc` (R19) and `10.097 kpc` (X23 maser).

### B2. Sensitivity to `R_sun` Harmonization (Native vs. Harmonized Geometry)
Applying the heliocentric-preserving rigid translation (`Delta Y = -28 pc` for R19/X23, `-155 pc` for D25; differential `127 pc`):
- `R19 -> X23` and `X23 -> R19`: strictly unchanged (`Delta median = 0.000 kpc`, `Delta RMS <= 5.6e-17 kpc`).
- `R19 -> D25`: median `3.901 -> 3.875 kpc` (`-26.0 pc`), RMS `5.317 -> 5.293 kpc` (`-23.1 pc`).
- `D25 -> R19`: median `6.079 -> 6.121 kpc` (`+41.3 pc`), RMS `8.756 -> 8.796 kpc` (`+39.7 pc`).
- `X23 -> D25`: median `5.203 -> 5.166 kpc` (`-36.8 pc`), RMS `6.264 -> 6.223 kpc` (`-41.7 pc`).
- `D25 -> X23`: median `5.886 -> 5.952 kpc` (`+66.1 pc`), RMS `8.605 -> 8.656 kpc` (`+51.0 pc`).

### C. Spiral-arm tangencies (native `R_sun`)
- `R19_Scutum_Centaurus`: `l = 32.85 deg` (`d = 5.90 kpc`, `R = 4.52 kpc`)
- `X23_maser_Norma`: `l = 30.50 deg` (`d = 5.91 kpc`, `R = 4.28 kpc`)
- `R19_Norma`: `l = 25.97 deg` (`d = 6.06 kpc`, `R = 3.79 kpc`)
- `R19_Sagittarius_Carina`: `l = 47.48 deg` (`d = 5.40 kpc`, `R = 6.01 kpc`)
- `X23_maser_Sagittarius`: `l = 49.66 deg` (`d = 5.13 kpc`, `R = 6.21 kpc`)
- `D25_Scutum` (Q4): `l = 317.16 deg` (`d = 7.10 kpc`, `R = 5.72 kpc`)
- `D25_Sagittarius_Carina` (Q4): `l = 282.29 deg` (`d = 3.88 kpc`, `R = 8.36 kpc`)

### D. X23 Perseus–Sagittarius bifurcation lies beyond Sagittarius's fitted domain
- Analytical intersection (native `R_sun = 8.15 kpc`):
  - `beta = 157.76 deg` (inside X23 Perseus `[-10, 160]`, **outside** X23 Sagittarius `[26, 150]`).
  - `R = 5.929 kpc`, `X = +2.243 kpc`, `Y = -5.488 kpc`.
  - Heliocentric distance `d = 13.821 kpc`, Galactic longitude `l = 9.34 deg`.
- First-order marginal radial uncertainty of each individual curve evaluated at `beta = 157.76 deg` (independent perturbations, no published covariance):
  - X23 Perseus: `sigma_R = 0.295 kpc` (5.0%).
  - X23 Sagittarius: `sigma_R = 0.733 kpc` (12.4%), driven largely by `sigma_psi = 5.1 deg` and `sigma_R_ref = 0.65 kpc`.
  - **Caveat**: These individual-curve radial uncertainties are **not** the uncertainty on the `(beta_*, R_*)` intersection position itself, which requires separate propagation of the joint intersection equation and remains conditional on the assumed logarithmic-spiral forms.

## 3. Outputs Generated
- Tables: `outputs/experiment_a/tables/`
  - `model_coverage_and_arclength.csv`
  - `radii_at_beta_0deg.csv`
  - `radial_differences_summary.csv`
  - `nearest_curve_distances.csv` (native)
  - `nearest_curve_distances_harmonized.csv` (harmonized, `R_sun = 8.122 kpc`)
  - `harmonization_sensitivity.csv` (native vs. harmonized deltas)
  - `spiral_arm_tangencies.csv`
  - `experiment_a_metadata.json`
- Figures: `outputs/experiment_a/figures/`
  - `fig_a1_independent_models.png`
  - `fig_a2_overlaid_models.png`
  - `fig_a3_ln_radius_vs_azimuth.png`
  - `fig_a4_quantitative_differences.png`
  - `fig_a5_constrained_vs_unconstrained.png`
  - `fig_a6_parameter_sensitivity.png`

## 4. Systematic Caveats & Metadata Notes
1. Solar Galactocentric distance differs across the original fits (`R19/X23: 8.15 kpc`, `D25: 8.277 kpc`, planned comparison/DR4 frame: `8.122 kpc`); published Galactocentric arm parameters are not rescaled. Figures A1 and A2 now enforce matching `frame_mode` for both curves and plotted Sun/GC coordinates (`harmonized` by default).
2. **R19 fourth-quadrant gas-emission tangency priors** (`±2 deg` prior uncertainty): 3-kpc (`337°` prior / `337.0°` fitted), Norma (`328°` / `327.5°`), Scutum-Centaurus (`308°` / `306.1°`), and Sagittarius-Carina (`283°` / `285.6°`), recorded in `data/models/model_connections.yaml` and overlaid on Figure A5.
3. **D25 sample counts**: `n_sources_total = 2857` (full dynamically young Cepheid sample), `n_sources_fit_sample = 1331` (stars in `[-90, 0] deg`, Table 1), `n_sources_arm = None` (not individually assigned to arms).
4. **X23 unresolved connectivity**: `parent_arm_id = "unknown"` for `Outer` and `Carina` in both X23 parameter tables, reflecting X23 Section 4.1.
5. Non-tabulated global connections are documented qualitatively in `data/models/model_connections.yaml` and excluded from quantitative distance metrics.
6. Parameter uncertainties are marginal (no published covariance matrices); Monte Carlo bands and `sigma_R` values represent sensitivity estimates rather than formal posteriors.
7. Experiment A satisfies the criteria to proceed to Experiment B (acquiring and comparing the observational catalogs: Xu et al. 2023 masers, Skowron et al. 2025 infrared Cepheids, and Lin et al. 2026 young Cepheids).

