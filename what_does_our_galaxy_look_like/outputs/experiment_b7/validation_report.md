# Experiment B7 — Validation & Verification Report

- **Generated (UTC)**: `2026-12-24T16:54:53.431254+00:00`
- **Primary Gaia DR4 Reference**: [Section 4.3.1 (p. 19)](https://arxiv.org/pdf/2612.03531v1#page=19) and [Figure 22 (p. 20)](https://arxiv.org/pdf/2612.03531v1#page=20) of Gaia Collaboration et al. (2026).
- **SpiralMap Reference Commit**: `3f0c3aa05bb9023cbeca1fb56f42a8a857bf4e66` (`2026-05-28T06:39:46Z`)
- **Pre-run / Post-run Checksums Verified**: `175` existing files, `all_preserved = True` (`0` missing, `0` modified).

## 1. Independent Mathematical Validation of New Models (`model_validation.csv`)
All **24/24** analytical and publication benchmark checks passed (`passed == True`).

| Model | Variant | Arm / Target | Check | Max Abs Error | Pass |
|---|---|---|---|---:|:---:|
| `L06` | `Table1_R85` | Arm 1 | `solar_circle_crossing_and_pitch` | `5.44e-09` | PASS |
| `L06` | `Table1_R85` | Arm 2 | `solar_circle_crossing_and_pitch` | `5.44e-09` | PASS |
| `L06` | `Table1_R85` | Arm 3 | `solar_circle_crossing_and_pitch` | `5.33e-10` | PASS |
| `L06` | `Table1_R85` | Arm 4 | `solar_circle_crossing_and_pitch` | `2.07e-09` | PASS |
| `HH14_HII` | `R83_Theta239` | arm-1..arm-6 | `pl_pitch_angle_derivative` | `6.58e-08` | PASS |
| `HH14_HII` | `R83_Theta239` | inner_tangencies | `table3_tangent_directions` | `6.90e-02` | PASS |
| `HH14_MULTI` | `R83_Theta239` | arm-1..arm-6 | `pl_pitch_angle_derivative` | `6.97e-08` | PASS |
| `HH14_MULTI` | `R83_Theta239` | inner_tangencies | `table3_tangent_directions` | `6.04e-02` | PASS |
| `HH14_HII` | `R85_Theta220` | arm-1..arm-6 | `pl_pitch_angle_derivative` | `9.53e-08` | PASS |
| `HH14_HII` | `R85_Theta220` | inner_tangencies | `table3_tangent_directions` | `9.90e-02` | PASS |
| `HH14_MULTI` | `R85_Theta220` | arm-1..arm-6 | `pl_pitch_angle_derivative` | `9.63e-08` | PASS |
| `HH14_MULTI` | `R85_Theta220` | inner_tangencies | `table3_tangent_directions` | `1.17e-01` | PASS |
| `S24` | `M2b` | Perseus | `kink_continuity_and_pitch` | `4.46e-09` | PASS |
| `S24` | `M2b` | Outer | `kink_continuity_and_pitch` | `2.57e-09` | PASS |
| `S24` | `M2b` | OSC | `kink_continuity_and_pitch` | `6.07e-09` | PASS |
| `S24` | `M2a` | Perseus | `kink_continuity_and_pitch` | `1.80e-09` | PASS |
| `S24` | `M2a` | Outer | `kink_continuity_and_pitch` | `2.64e-09` | PASS |
| `S24` | `M2a` | OSC | `kink_continuity_and_pitch` | `3.52e-09` | PASS |
| `S24` | `M1b` | Perseus | `kink_continuity_and_pitch` | `5.71e-09` | PASS |
| `S24` | `M1b` | Outer | `kink_continuity_and_pitch` | `2.08e-09` | PASS |
| `S24` | `M1b` | OSC | `kink_continuity_and_pitch` | `5.47e-09` | PASS |
| `S24` | `M1a` | Perseus | `kink_continuity_and_pitch` | `3.39e-10` | PASS |
| `S24` | `M1a` | Outer | `kink_continuity_and_pitch` | `2.57e-09` | PASS |
| `S24` | `M1a` | OSC | `kink_continuity_and_pitch` | `6.07e-09` | PASS |

## 2. Verification Against Gaia DR4 Figure 22 (p. 20) & AST-Parsed SpiralMap (`gaia_prescription_validation.csv`)
> **Scope note:** `fig_b7_03b_gaia_style_comparison.png` is a **methodological adaptation**, not an exact reproduction of Gaia Figure 22 (p. 20). Verification parses pinned `SpiralMap/models_.py` directly via Python AST rather than re-transcribing dictionaries, and uses precise statuses (`coefficients_verified`, `consistent_with_published_parameters`, `consistent_variant`) rather than claiming pixel-level curve extraction.

| Model | In Gaia Fig. 22 | Verification Status | Max Diff vs. SpiralMap (kpc) | Differences vs. Gaia Fig. 22 |
|---|:---:|---|---:|---|
| `L06` | Yes | `consistent_with_published_parameters` | 0.5250 | Different Cepheid sample (789 vs 3,588) & R_sun (8.122 vs 8.277); Gaia Fig. 22 includes inward curve inside R=8.5 kpc |
| `HH14_HII` | Yes | `coefficients_verified` | 0.0000 | Different Cepheid sample (789 vs 3,588) & R_sun; B7 retains Table 4 Local Arm omitted in Gaia Fig. 22 |
| `HH14_MULTI` | Yes | `coefficients_verified` | 0.0000 | Different Cepheid sample (789 vs 3,588) & R_sun; B7 retains Table 4 Local Arm (added to SpiralMap Feb 2026, absent in Fig. 22) |
| `S24` | Yes | `consistent_variant` | N/A | Different Cepheid sample (789 vs 3,588) & R_sun; Gaia Fig. 22 plots continuous curves across anti-center gap while B7 primary preserves gap |
| `D25` | Yes | `consistent_with_published_parameters` | 0.0850 | Different Cepheid sample (789 vs 3,588) & R_sun; B7 primary uses [-90, 0] deg fit interval while Gaia Fig. 22 includes [-120, +60] deg extrapolation |
| `R19` | No | `not_in_gaia_fig22` | 0.0000 | N/A (not plotted in Gaia Fig. 22) |
| `X23` | No | `not_in_gaia_fig22` | 0.0000 | N/A (not plotted in Gaia Fig. 22) |

## 3. Point-to-Arm Numerical Convergence (`0.008 kpc` vs `0.002 kpc` exact segment projection)
| Model | Median |Δd| (kpc) | 99th-pct |Δd| (kpc) | Max |Δd| (kpc) |
|---|---:|---:|---:|
| `L06` | `2.66e-07` | `6.91e-07` | `8.24e-07` |
| `HH14_HII` | `4.92e-07` | `1.27e-06` | `2.72e-03` |
| `HH14_MULTI` | `4.77e-07` | `1.35e-06` | `4.05e-03` |
| `R19` | `0.00e+00` | `7.62e-07` | `8.28e-07` |
| `X23` | `1.81e-07` | `7.85e-07` | `8.41e-07` |
| `S24` | `3.62e-07` | `7.51e-07` | `8.71e-07` |
| `D25` | `0.00e+00` | `7.78e-07` | `8.63e-07` |

## 4. Monte Carlo Nearest-Vertex (`cKDTree`) vs. Exact Segment Projection Audit
The 10,000-realization Monte Carlo engine evaluates distances via `cKDTree` **nearest sampled vertex** (spacing `≤ 0.008 kpc`), not exact analytical segment projection. Tested across all 789 DR4 Cepheid positions:

| Model | Median |Δd| (kpc) | 99th-pct |Δd| (kpc) | Max |Δd| (kpc) |
|---|---:|---:|---:|
| `L06` | `4.78e-07` | `6.22e-05` | `2.41e-03` |
| `HH14_HII` | `2.14e-06` | `1.43e-04` | `1.23e-03` |
| `HH14_MULTI` | `2.06e-06` | `9.59e-05` | `8.04e-04` |
| `R19` | `0.00e+00` | `9.42e-05` | `7.16e-04` |
| `X23` | `5.31e-07` | `9.60e-05` | `2.04e-03` |
| `S24` | `5.51e-07` | `2.75e-05` | `7.52e-05` |
| `D25` | `0.00e+00` | `3.96e-05` | `3.93e-04` |

## 5. Exact Reproduction of Experiment B6 Reid–Xu Q1 Benchmark
- Matched Q1 Cepheids: `N = 353` (expected `353`)
- Skowron (2025) distances: `R19 = 457.84 pc` (B6: `457.84 pc`), `X23 = 427.22 pc` (B6: `427.22 pc`)
- Recalculated Gaia DR4 distances: `R19 = 508.43 pc` (B6: `508.43 pc`), `X23 = 481.46 pc` (B6: `481.46 pc`)

## 6. Gaia DR4 Supplementary Catalog Availability Recheck (Section 7.3)
- Checked UTC: `2026-12-24T16:53:44.621351+00:00`
- CDS Strasbourg status: `error:HTTPError`
- VizieR Harvard mirror (`2612.03531` / `2612.03559`): `not_found` / `not_found`
- Consequently, B7 retains the B6 recalculated paired DR4 Cepheid sample (`N = 789`), clearly distinguished from Gaia's `3,588` high-reliability DCEPs.
