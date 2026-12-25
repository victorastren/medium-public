# Experiment B9 — Independent Published Model Validation Report

- **Independent checks passed:** **138/138** (zero transcription or equation errors in B7/B8).
- All five Gaia Figure 22 models (`L06`, `HH14_HII`, `HH14_MULTI`, `S24`, `D25`) were implemented from scratch directly from the raw LaTeX/HTML original publications (`astrophspiral.tex`, `ms.tex`, `sun_2024_2411.11220v1.html`, `aa51100_24final.tex`), without importing B7/B8 equations or parameter dictionaries.
- **Key independent findings:**
  1. `B7_B8_EXISTING` matches `ORIGINAL_NATIVE` to `<= 0.03 pc` across `HH14_HII`, `HH14_MULTI`, `S24`, and `D25`, and `3.6 pc` on `L06` (due strictly to `8.5` vs `8.6 kpc` inner boundary).
  2. `Hou & Han (2014)` Table 4 includes a Local Arm for BOTH `H II` (`R_i=8.10, theta_i=52.2°, psi=2.36°`) and `all three tracers` (`R_i=8.17, theta_i=57.8°, psi=2.84°`). Pinned `SpiralMap` (`3f0c3aa`) omits the Local Arm for `HH14_HII`, whereas our B7 implementation preserved it accurately.
  3. `Sun et al. (2024)` is absent from pinned `SpiralMap` (`3f0c3aa`).
  4. Complementary provenance audit confirmed native `R_0` and fitted segment counts across all 8 remaining B8 models (`R19`, `X23`, `TC93`, `CG21`, `L26_NEW` + variants, `V95`, `D00_NIR`, `LEM22`).

## Independent mathematical & cross-check table
| model_id | arm | check | expected | measured | abs_error | tolerance | passed | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L06 | Arm 1 | solar_circle_crossing_kpc | 8.5 | 8.5 | 0.0000 | 0.0000 | True |  |
| L06 | Arm 1 | numerical_pitch_deg | 24.0 | 24.000000 | 0.0000 | 0.0001 | True |  |
| L06 | Arm 2 | solar_circle_crossing_kpc | 8.5 | 8.5 | 0.0000 | 0.0000 | True |  |
| L06 | Arm 2 | numerical_pitch_deg | 24.0 | 24.000000 | 0.0000 | 0.0001 | True |  |
| L06 | Arm 3 | solar_circle_crossing_kpc | 8.5 | 8.5 | 0.0000 | 0.0000 | True |  |
| L06 | Arm 3 | numerical_pitch_deg | 25.0 | 25.000000 | 0.0000 | 0.0001 | True |  |
| L06 | Arm 4 | solar_circle_crossing_kpc | 8.5 | 8.5 | 0.0000 | 0.0000 | True |  |
| L06 | Arm 4 | numerical_pitch_deg | 21.0 | 21.000000 | 0.0000 | 0.0001 | True |  |
| HH14_HII | HII_R83_arm-1 | numerical_vs_analytic_Pprime_deg | 0.0 | 4.79e-12 | 0.0000 | 0.0001 | True | Pitch varies from 7.03 to 8.09 deg (NOT constant!) |
| HH14_HII | HII_R83_arm-2 | numerical_vs_analytic_Pprime_deg | 0.0 | 2.93e-05 | 0.0000 | 0.0001 | True | Pitch varies from -10.37 to 12.97 deg (NOT constant!) |
| HH14_HII | HII_R83_arm-3 | numerical_vs_analytic_Pprime_deg | 0.0 | 1.40e-05 | 0.0000 | 0.0001 | True | Pitch varies from -3.41 to 12.77 deg (NOT constant!) |
| HH14_HII | HII_R83_arm-4 | numerical_vs_analytic_Pprime_deg | 0.0 | 9.04e-12 | 0.0000 | 0.0001 | True | Pitch varies from 10.18 to 11.87 deg (NOT constant!) |
| HH14_HII | HII_R83_arm-5 | numerical_vs_analytic_Pprime_deg | 0.0 | 7.96e-12 | 0.0000 | 0.0001 | True | Pitch varies from 12.08 to 13.69 deg (NOT constant!) |
| HH14_HII | HII_R83_arm-6 | numerical_vs_analytic_Pprime_deg | 0.0 | 1.81e-11 | 0.0000 | 0.0001 | True | Pitch varies from 8.15 to 19.65 deg (NOT constant!) |
| HH14_HII | HII_R83_tangent_Near 3 kpc | table3_tangent_deg | 23.8 | 23.87 | 0.0690 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R83_tangent_Scutum | table3_tangent_deg | 32.5 | 32.52 | 0.0185 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R83_tangent_Sagittarius | table3_tangent_deg | 49.7 | 49.67 | 0.0344 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R83_tangent_Carina | table3_tangent_deg | 288.9 | 288.89 | 0.0077 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R83_tangent_Centaurus | table3_tangent_deg | 310.2 | 310.24 | 0.0383 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R83_tangent_Norma | table3_tangent_deg | 327.3 | 327.30 | 0.0011 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R83_arm-1 | numerical_vs_analytic_Pprime_deg | 0.0 | 4.54e-12 | 0.0000 | 0.0001 | True | Pitch varies from 7.30 to 8.74 deg (NOT constant!) |
| HH14_MULTI | MULTI_R83_arm-2 | numerical_vs_analytic_Pprime_deg | 0.0 | 2.93e-05 | 0.0000 | 0.0001 | True | Pitch varies from -10.57 to 12.59 deg (NOT constant!) |
| HH14_MULTI | MULTI_R83_arm-3 | numerical_vs_analytic_Pprime_deg | 0.0 | 1.50e-05 | 0.0000 | 0.0001 | True | Pitch varies from -3.64 to 11.37 deg (NOT constant!) |
| HH14_MULTI | MULTI_R83_arm-4 | numerical_vs_analytic_Pprime_deg | 0.0 | 7.70e-12 | 0.0000 | 0.0001 | True | Pitch varies from 8.74 to 9.86 deg (NOT constant!) |
| HH14_MULTI | MULTI_R83_arm-5 | numerical_vs_analytic_Pprime_deg | 0.0 | 7.48e-12 | 0.0000 | 0.0001 | True | Pitch varies from 6.69 to 13.85 deg (NOT constant!) |
| HH14_MULTI | MULTI_R83_arm-6 | numerical_vs_analytic_Pprime_deg | 0.0 | 1.18e-11 | 0.0000 | 0.0001 | True | Pitch varies from 4.58 to 10.70 deg (NOT constant!) |
| HH14_HII | HII_R85_arm-1 | numerical_vs_analytic_Pprime_deg | 0.0 | 4.83e-12 | 0.0000 | 0.0001 | True | Pitch varies from 5.05 to 7.97 deg (NOT constant!) |
| HH14_HII | HII_R85_arm-2 | numerical_vs_analytic_Pprime_deg | 0.0 | 3.98e-05 | 0.0000 | 0.0001 | True | Pitch varies from -15.46 to 12.18 deg (NOT constant!) |
| HH14_HII | HII_R85_arm-3 | numerical_vs_analytic_Pprime_deg | 0.0 | 2.77e-05 | 0.0000 | 0.0001 | True | Pitch varies from -11.00 to 12.82 deg (NOT constant!) |
| HH14_HII | HII_R85_arm-4 | numerical_vs_analytic_Pprime_deg | 0.0 | 5.63e-12 | 0.0000 | 0.0001 | True | Pitch varies from 2.07 to 18.61 deg (NOT constant!) |
| HH14_HII | HII_R85_arm-5 | numerical_vs_analytic_Pprime_deg | 0.0 | 8.43e-12 | 0.0000 | 0.0001 | True | Pitch varies from 8.54 to 15.82 deg (NOT constant!) |
| HH14_HII | HII_R85_arm-6 | numerical_vs_analytic_Pprime_deg | 0.0 | 2.17e-11 | 0.0000 | 0.0001 | True | Pitch varies from 8.29 to 18.24 deg (NOT constant!) |
| HH14_HII | HII_R85_tangent_Near 3 kpc | table3_tangent_deg | 24.3 | 24.40 | 0.0990 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R85_tangent_Scutum | table3_tangent_deg | 33.3 | 33.34 | 0.0428 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R85_tangent_Sagittarius | table3_tangent_deg | 51.1 | 51.13 | 0.0346 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R85_tangent_Carina | table3_tangent_deg | 286.1 | 286.12 | 0.0218 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R85_tangent_Centaurus | table3_tangent_deg | 310.2 | 310.18 | 0.0151 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_HII | HII_R85_tangent_Norma | table3_tangent_deg | 326.8 | 326.85 | 0.0481 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R85_arm-1 | numerical_vs_analytic_Pprime_deg | 0.0 | 5.77e-12 | 0.0000 | 0.0001 | True | Pitch varies from 4.48 to 7.61 deg (NOT constant!) |
| HH14_MULTI | MULTI_R85_arm-2 | numerical_vs_analytic_Pprime_deg | 0.0 | 3.98e-05 | 0.0000 | 0.0001 | True | Pitch varies from -15.62 to 12.01 deg (NOT constant!) |
| HH14_MULTI | MULTI_R85_arm-3 | numerical_vs_analytic_Pprime_deg | 0.0 | 3.78e-05 | 0.0000 | 0.0001 | True | Pitch varies from -9.87 to 12.83 deg (NOT constant!) |
| HH14_MULTI | MULTI_R85_arm-4 | numerical_vs_analytic_Pprime_deg | 0.0 | 7.02e-12 | 0.0000 | 0.0001 | True | Pitch varies from 5.82 to 14.34 deg (NOT constant!) |
| HH14_MULTI | MULTI_R85_arm-5 | numerical_vs_analytic_Pprime_deg | 0.0 | 6.79e-12 | 0.0000 | 0.0001 | True | Pitch varies from 7.63 to 14.08 deg (NOT constant!) |
| HH14_MULTI | MULTI_R85_arm-6 | numerical_vs_analytic_Pprime_deg | 0.0 | 1.17e-11 | 0.0000 | 0.0001 | True | Pitch varies from 7.12 to 11.52 deg (NOT constant!) |
| HH14_MULTI | MULTI_R85_tangent_Near 3 kpc | table3_tangent_deg | 24.9 | 25.02 | 0.1165 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R85_tangent_Scutum | table3_tangent_deg | 33.6 | 33.64 | 0.0434 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R85_tangent_Sagittarius | table3_tangent_deg | 50.8 | 50.81 | 0.0067 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R85_tangent_Carina | table3_tangent_deg | 286.5 | 286.50 | 0.0014 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R85_tangent_Centaurus | table3_tangent_deg | 310.1 | 310.10 | 0.0030 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| HH14_MULTI | MULTI_R85_tangent_Norma | table3_tangent_deg | 326.6 | 326.64 | 0.0392 | 2.5000 | True | Direct geometric extrema of polynomial-log arms vs. Table 3 published tangencies. |
| S24 | M1a_Perseus | kink_continuity_kpc | 10.1 | 10.1 | 0.0000 | 0.0000 | True |  |
| S24 | M1a_Perseus_lo | numerical_pitch_deg | 9.8 | 9.800000 | 0.0000 | 0.0001 | True |  |
| S24 | M1a_Perseus_hi | numerical_pitch_deg | 9.8 | 9.800000 | 0.0000 | 0.0001 | True |  |
| S24 | M1a_Outer | kink_continuity_kpc | 13.3 | 13.3 | 0.0000 | 0.0000 | True |  |
| S24 | M1a_Outer_lo | numerical_pitch_deg | 3.5 | 3.500000 | 0.0000 | 0.0001 | True |  |
| S24 | M1a_Outer_hi | numerical_pitch_deg | 11.1 | 11.100000 | 0.0000 | 0.0001 | True |  |
| S24 | M1a_OSC | kink_continuity_kpc | 16.2 | 16.2 | 0.0000 | 0.0000 | True |  |
| S24 | M1a_OSC_lo | numerical_pitch_deg | 12.3 | 12.300000 | 0.0000 | 0.0001 | True |  |
| S24 | M1a_OSC_hi | numerical_pitch_deg | 12.3 | 12.300000 | 0.0000 | 0.0001 | True |  |
| S24 | M1b_Perseus | kink_continuity_kpc | 9.7 | 9.7 | 0.0000 | 0.0000 | True |  |
| S24 | M1b_Perseus_lo | numerical_pitch_deg | 9.0 | 9.000000 | 0.0000 | 0.0001 | True |  |
| S24 | M1b_Perseus_hi | numerical_pitch_deg | 9.0 | 9.000000 | 0.0000 | 0.0001 | True |  |
| S24 | M1b_Outer | kink_continuity_kpc | 13.2 | 13.2 | 0.0000 | 0.0000 | True |  |
| S24 | M1b_Outer_lo | numerical_pitch_deg | 3.6 | 3.600000 | 0.0000 | 0.0001 | True |  |
| S24 | M1b_Outer_hi | numerical_pitch_deg | 11.0 | 11.000000 | 0.0000 | 0.0001 | True |  |
| S24 | M1b_OSC | kink_continuity_kpc | 16.2 | 16.2 | 0.0000 | 0.0000 | True |  |
| S24 | M1b_OSC_lo | numerical_pitch_deg | 12.5 | 12.500000 | 0.0000 | 0.0001 | True |  |
| S24 | M1b_OSC_hi | numerical_pitch_deg | 12.5 | 12.500000 | 0.0000 | 0.0001 | True |  |
| S24 | M2a_Perseus | kink_continuity_kpc | 10.1 | 10.1 | 0.0000 | 0.0000 | True |  |
| S24 | M2a_Perseus_lo | numerical_pitch_deg | 9.7 | 9.700000 | 0.0000 | 0.0001 | True |  |
| S24 | M2a_Perseus_hi | numerical_pitch_deg | 9.7 | 9.700000 | 0.0000 | 0.0001 | True |  |
| S24 | M2a_Outer | kink_continuity_kpc | 13.5 | 13.5 | 0.0000 | 0.0000 | True |  |
| S24 | M2a_Outer_lo | numerical_pitch_deg | 3.2 | 3.200000 | 0.0000 | 0.0001 | True |  |
| S24 | M2a_Outer_hi | numerical_pitch_deg | 11.1 | 11.100000 | 0.0000 | 0.0001 | True |  |
| S24 | M2a_OSC | kink_continuity_kpc | 16.3 | 16.3 | 0.0000 | 0.0000 | True |  |
| S24 | M2a_OSC_lo | numerical_pitch_deg | 12.2 | 12.200000 | 0.0000 | 0.0001 | True |  |
| S24 | M2a_OSC_hi | numerical_pitch_deg | 12.2 | 12.200000 | 0.0000 | 0.0001 | True |  |
| S24 | M2b_Perseus | kink_continuity_kpc | 9.8 | 9.8 | 0.0000 | 0.0000 | True |  |
| S24 | M2b_Perseus_lo | numerical_pitch_deg | 8.8 | 8.800000 | 0.0000 | 0.0001 | True |  |
| S24 | M2b_Perseus_hi | numerical_pitch_deg | 8.8 | 8.800000 | 0.0000 | 0.0001 | True |  |
| S24 | M2b_Outer | kink_continuity_kpc | 13.4 | 13.4 | 0.0000 | 0.0000 | True |  |
| S24 | M2b_Outer_lo | numerical_pitch_deg | 3.5 | 3.500000 | 0.0000 | 0.0001 | True |  |
| S24 | M2b_Outer_hi | numerical_pitch_deg | 10.9 | 10.900000 | 0.0000 | 0.0001 | True |  |
| S24 | M2b_OSC | kink_continuity_kpc | 16.4 | 16.4 | 0.0000 | 0.0000 | True |  |
| S24 | M2b_OSC_lo | numerical_pitch_deg | 12.3 | 12.300000 | 0.0000 | 0.0001 | True |  |
| S24 | M2b_OSC_hi | numerical_pitch_deg | 12.3 | 12.300000 | 0.0000 | 0.0001 | True |  |
| D25 | Scutum | ref_radius_phi0_kpc | 4.758821 | 4.758821 | 0.0000 | 0.0000 | True |  |
| D25 | Scutum | numerical_pitch_deg | 10.4 | 10.400000 | 0.0000 | 0.0001 | True |  |
| D25 | Sgr-Car | ref_radius_phi0_kpc | 7.389056 | 7.389056 | 0.0000 | 0.0000 | True |  |
| D25 | Sgr-Car | numerical_pitch_deg | 14.7 | 14.700000 | 0.0000 | 0.0001 | True |  |
| D25 | Orion | ref_radius_phi0_kpc | 9.487736 | 9.487736 | 0.0000 | 0.0000 | True |  |
| D25 | Orion | numerical_pitch_deg | 15.8 | 15.800000 | 0.0000 | 0.0001 | True |  |
| D25 | Perseus | ref_radius_phi0_kpc | 11.822447 | 11.822447 | 0.0000 | 0.0000 | True |  |
| D25 | Perseus | numerical_pitch_deg | 21.5 | 21.500000 | 0.0000 | 0.0001 | True |  |
| L06 | Arm 1 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| L06 | Arm 2 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| L06 | Arm 3 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| L06 | Arm 4 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | arm-1 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | arm-2 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | arm-3 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | arm-4 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | arm-5 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | arm-6 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_HII | Local Arm | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 5.0000 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | arm-1 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | arm-2 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | arm-3 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | arm-4 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | arm-5 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | arm-6 | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| HH14_MULTI | Local Arm | independent_vs_B7_existing_max_kpc | 0.0 | 0.00241 (med 0.00000) | 0.0024 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| S24 | Perseus | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| S24 | Perseus | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| S24 | Outer | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| S24 | Outer | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| S24 | OSC | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| S24 | OSC | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| D25 | Scutum | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| D25 | Sgr-Car | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| D25 | Orion | independent_vs_B7_existing_max_kpc | 0.0 | 0.00000 (med 0.00000) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| D25 | Perseus | independent_vs_B7_existing_max_kpc | 0.0 | 0.00002 (med 0.00001) | 0.0000 | 0.0500 | True | Exact agreement with B7/B8 existing implementation. |
| R19 | provenance_audit | native_r_sun_kpc | 8.15 | 8.15 | 0.0000 | 0.0000 | True | Reid et al. (2019) ApJ 885, 131, Table 2 |
| R19 | provenance_audit | fitted_segment_count_ge | 7 | 7 | 0.0000 | 0.0000 | True | Reid et al. (2019) ApJ 885, 131, Table 2 |
| X23 | provenance_audit | native_r_sun_kpc | 8.15 | 8.15 | 0.0000 | 0.0000 | True | Xu et al. (2023) ApJ 947, 54, Table 2 |
| X23 | provenance_audit | fitted_segment_count_ge | 11 | 11 | 0.0000 | 0.0000 | True | Xu et al. (2023) ApJ 947, 54, Table 2 |
| TC93 | provenance_audit | native_r_sun_kpc | 8.5 | 8.5 | 0.0000 | 0.0000 | True | Taylor & Cordes (1993) ApJ 411, 674, Table 1 |
| TC93 | provenance_audit | fitted_segment_count_ge | 4 | 4 | 0.0000 | 0.0000 | True | Taylor & Cordes (1993) ApJ 411, 674, Table 1 |
| CG21 | provenance_audit | native_r_sun_kpc | 8.178 | 8.178 | 0.0000 | 0.0000 | True | Castro-Ginard et al. (2021) A&A 652, A162, Table 1 |
| CG21 | provenance_audit | fitted_segment_count_ge | 4 | 4 | 0.0000 | 0.0000 | True | Castro-Ginard et al. (2021) A&A 652, A162, Table 1 |
| L26_NEW | provenance_audit | native_r_sun_kpc | 8.15 | 8.15 | 0.0000 | 0.0000 | True | Lin et al. (2026a) ApJL 1009, L33, Table 3 |
| L26_NEW | provenance_audit | fitted_segment_count_ge | 7 | 7 | 0.0000 | 0.0000 | True | Lin et al. (2026a) ApJL 1009, L33, Table 3 |
| V95 | provenance_audit | native_r_sun_kpc | 8.0 | 8.0 | 0.0000 | 0.0000 | True | Vallee (1995) ApJ 454, 119 (doi:10.1086/176470) |
| V95 | provenance_audit | fitted_segment_count_ge | 4 | 4 | 0.0000 | 0.0000 | True | Vallee (1995) ApJ 454, 119 (doi:10.1086/176470) |
| D00_NIR | provenance_audit | native_r_sun_kpc | 8.0 | 8.0 | 0.0000 | 0.0000 | True | Drimmel (2000) A&A 358, L13 (2 main arms only) |
| D00_NIR | provenance_audit | fitted_segment_count_ge | 2 | 2 | 0.0000 | 0.0000 | True | Drimmel (2000) A&A 358, L13 (2 main arms only) |
| LEM22 | provenance_audit | native_r_sun_kpc | 8.2 | 8.2 | 0.0000 | 0.0000 | True | Lemasle et al. (2022) A&A 668, A40, Table 4 |
| LEM22 | provenance_audit | fitted_segment_count_ge | 18 | 18 | 0.0000 | 0.0000 | True | Lemasle et al. (2022) A&A 668, A40, Table 4 |
