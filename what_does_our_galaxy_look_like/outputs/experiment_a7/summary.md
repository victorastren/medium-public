# Experiment A7 — Reconstruction of Published Global Spiral-Arm Networks

## Data Acquisition Summary
- **Reid et al. (2019)**: Retrieved 24 official `*.2019` arm locus files (19 core major segments + spurs imported) from the Bayesian Distance Calculator v2.4 (`mriener/BD_wrapper`, `R_sun = 8.150 kpc`).
- **Xu et al. (2023)**: Reused analytical fits (`xu_2023_maser.csv`, `xu_2023_ob2.csv`) and extracted exact vector paths of Figure 5 dotted/dash-dot extensions, Centaurus branch, and proposed bar connections from the arXiv e-print `Spiral_arms.pdf` (converted via `pdftocairo -svg`).
- **Lin et al. (2026)** (`arXiv:2609.34208`): No public GitHub, Zenodo, VizieR, or supplementary model-locus files linked in the preprint.
- **Drimmel et al. (2025)**: Reused `drimmel_2025.csv` unchanged (no far-side global connectivity prescribed by the authors).

## Vector Calibration Accuracy (Xu et al. 2023 Figure 5)
| Arm | Mean residual (kpc) | Max residual (kpc) | Vertices |
|---|---:|---:|---:|
| Norma | 0.00069 | 0.00112 | 106 |
| Sagittarius | 0.00167 | 0.00368 | 109 |
| Perseus | 0.00287 | 0.00523 | 75 |
| Local | 0.00107 | 0.00183 | 45 |
| Outer | 0.00219 | 0.00383 | 84 |
| Carina | 0.00093 | 0.00165 | 23 |

> **Qualification:** The SVG reconstruction residual (~5 pc maximum) measures **graphical extraction accuracy** relative to the analytical curves plotted in Figure 5, **not** the physical/astrophysical uncertainty in the true positions of the Milky Way spiral arms.

## Upstream Data Hygiene
- Raw `3kN_lbvRBD.2019` (unchanged on disk) contains two apparent 1-kpc digit typos in the hand-entered rows at `l = 339°` and `338°` (`β = -47°, -57°`). Verification against neighboring rows, tabulated heliocentric distances `D`, Galactic longitudes `l`, and the file's own logarithmic-spiral parameters (`R_ref = 3.52 kpc`, `β_ref = 15°`, `ψ = -4.20°`, `R_0 = 8.15 kpc`) confirms both values are missing `1 kpc`:

| `β` (deg) | `l_tab` (deg) | `D_tab` (kpc) | `R_raw` (kpc) | `R_corr` (kpc) | `R_model` (kpc) | `D(R_raw)` / `l(R_raw)` | `D(R_corr)` / `l(R_corr)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -37.560 (neighbor) | 340.000 | 5.865 | — | 3.291 | 3.291 | — | 5.893 / 340.097° |
| -47.000 | 339.000 | 6.400 | 2.250 | 3.250 | 3.251 | 6.817 / 346.032° | 6.392 / 338.169° |
| -57.000 | 338.000 | 7.000 | 2.210 | 3.210 | 3.210 | 7.189 / 345.060° | 6.945 / 337.192° |
| -68.000 (neighbor) | 337.064 | 7.530 | — | 3.165 | 3.165 | — | 7.557 / 337.151° |

`parse_bdc_v24_file()` corrects only those two rows (`2.25 → 3.25`, `2.21 → 3.21 kpc`) on load and logs the adjustment in segment notes and `provenance.json`. The raw upstream file remains unmodified.

## Benchmarks & Arm Lengths (R_GC ≤ 15 kpc)
- **X23 Perseus–Sagittarius nominal intersection**: `β = 157.76°`, `R = 5.93 kpc`, `d = 13.82 kpc`, `l = 9.34°` (inferred_beyond_sagittarius_fit_limit).
- **R19**: Experiment A fitted-only = `68.05 kpc`; BDC v2.4 extended = `227.82 kpc` (Lin et al. 2026 reported `222.5 kpc`; small ~5.3 kpc difference likely reflects inclusion/exclusion of shorter spurs such as `LoS`).
- **X23**: Experiment A maser fitted-only = `76.19 kpc`; maser + Fig. 5 extensions = `131.00 kpc` (Lin et al. 2026 reported `172.8 kpc`).

> **Qualification:** The discrepancy between our extended Xu network length (`131.00 kpc`) and the `172.8 kpc` reported by Lin et al. (2026) reflects **differences in which segments are included in the reconstructed networks** (we intentionally omit unresolved far-side continuations not drawn in Xu et al. 2023 Fig. 5), and should **not** be interpreted directly as a reconstruction error.

## Unresolved Connections (Recorded in Metadata Only)
- **X23 / `X23_unresolved_outer_connectivity`**: Authors explicitly leave unresolved whether the Outer arm connects to an inner arm.
- **X23 / `X23_unresolved_carina_sagittarius`**: Carina and Sagittarius are fitted separately; authors question whether they form a single arm.
- **D25 / `D25_unresolved_far_side`**: Drimmel et al. do not prescribe global far-side connections beyond the recommended fitting interval.
