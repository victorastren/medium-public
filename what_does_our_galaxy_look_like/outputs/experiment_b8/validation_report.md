# Experiment B8 — Model & Coordinate Validation Report

- Checks passed: **111/111**
- `TC93` anchor points cross-checked via safe AST extraction against pinned `SpiralMap/models_.py`.
- `CG21` and `L26_*` pitch angles & reference radii verified analytically from generated polylines.
- `V95` verified with corrected citation (`doi:10.1086/176470`, 3–13 kpc).
- `D00_NIR` verified strictly 2 main stellar arms ONLY (phase-shifted dust interarms excluded).
- `LEM22` verified all 18 Table 4 segments recovered with native Group IDs preserved.

| model_id | check_name | expected | measured | abs_error | tolerance | passed | validation_status | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TC93 | Arm1_spiralmap_ast_theta | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm1_spiralmap_ast_r | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm1_endpoints_kpc | (3.53, 5.81) | (3.5300, 5.8100) | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm2_spiralmap_ast_theta | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm2_spiralmap_ast_r | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm2_endpoints_kpc | (3.76, 8.20) | (3.7600, 8.2000) | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm3_spiralmap_ast_theta | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm3_spiralmap_ast_r | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm3_endpoints_kpc | (4.90, 9.57) | (4.9000, 9.5700) | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm4_spiralmap_ast_theta | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm4_spiralmap_ast_r | 0.0 | 0.00e+00 | 0.0000 | 0.0000 | True | geometry_verified |  |
| TC93 | Arm4_endpoints_kpc | (5.92, 12.08) | (5.9200, 12.0800) | 0.0000 | 0.0000 | True | geometry_verified |  |
| CG21 | Perseus_r_ref | 10.88 | 10.8799991471 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Perseus_pitch_deg | 9.8 | 9.79999991 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Perseus_endpoints_kpc | (11.1422, 8.0192) | (11.142230, 8.019194) | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Local_r_ref | 8.69 | 8.6899998426 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Local_pitch_deg | 8.9 | 8.89999994 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Local_endpoints_kpc | (9.2944, 8.0300) | (9.294358, 8.030012) | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Sagittarius_r_ref | 7.1 | 7.0999994665 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Sagittarius_pitch_deg | 10.6 | 10.60000000 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Sagittarius_endpoints_kpc | (8.1653, 5.7569) | (8.165290, 5.756897) | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Scutum_r_ref | 6.02 | 6.0199992648 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Scutum_pitch_deg | 14.9 | 14.89999996 | 0.0000 | 0.0000 | True | parameters_verified |  |
| CG21 | Scutum_endpoints_kpc | (6.8528, 3.6848) | (6.852776, 3.684816) | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_R19_A | Norma-Outer_r_ref | 6.23 | 6.2299983187 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Norma-Outer_pitch_deg | 9.75 | 9.75000005 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Scutum-Centaurus-OSC_r_ref | 6.08 | 6.0799985756 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Scutum-Centaurus-OSC_pitch_deg | 10.51 | 10.51000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Sagittarius-Carina_r_ref | 7.5 | 7.4999995345 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Sagittarius-Carina_pitch_deg | 11.15 | 11.14999998 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Perseus_r_ref | 8.5 | 8.4999991833 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Perseus_pitch_deg | 11.1 | 11.10000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Local_r_ref | 8.09 | 8.0899999627 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_A | Local_pitch_deg | 14.17 | 14.17000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Norma-Outer_r_ref | 6.27 | 6.2699981761 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Norma-Outer_pitch_deg | 9.22 | 9.21999993 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Scutum-Centaurus-OSC_r_ref | 6.14 | 6.1399987226 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Scutum-Centaurus-OSC_pitch_deg | 10.24 | 10.24000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Sagittarius-Carina_r_ref | 7.46 | 7.4599994242 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Sagittarius-Carina_pitch_deg | 13.04 | 13.03999999 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Perseus_r_ref | 8.66 | 8.6599988324 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Perseus_pitch_deg | 11.1 | 11.09999999 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Local_r_ref | 8.28 | 8.2799999414 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_R19_B | Local_pitch_deg | 7.93 | 7.93000005 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Norma_r_ref | 5.55 | 5.5499993469 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Norma_pitch_deg | 14.67 | 14.67000001 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Perseus_r_ref | 6.73 | 6.7299981965 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Perseus_pitch_deg | 9.59 | 9.58999994 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Centaurus_r_ref | 5.72 | 5.7199999466 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Centaurus_pitch_deg | 7.77 | 7.77000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Sagittarius_r_ref | 6.21 | 6.2099999530 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Sagittarius_pitch_deg | 2.89 | 2.89000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Carina_r_ref | 8.11 | 8.1099998029 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Carina_pitch_deg | 18.11 | 18.11000002 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Local_r_ref | 7.89 | 7.8899998803 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Local_pitch_deg | 13.53 | 13.53000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Outer_r_ref | 11.65 | 11.6499998106 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_A | Outer_pitch_deg | 3.57 | 3.57000000 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Norma_r_ref | 5.57 | 5.5699994463 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Norma_pitch_deg | 16.0 | 16.00000002 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Perseus_r_ref | 6.69 | 6.6899980696 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Perseus_pitch_deg | 10.11 | 10.11000006 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Centaurus_r_ref | 5.52 | 5.5199999091 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Centaurus_pitch_deg | 5.88 | 5.87999998 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Sagittarius_r_ref | 6.18 | 6.1799998985 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Sagittarius_pitch_deg | 3.83 | 3.82999999 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Carina_r_ref | 7.95 | 7.9499996933 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Carina_pitch_deg | 18.32 | 18.31999995 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Local_r_ref | 7.97 | 7.9699998770 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Local_pitch_deg | 11.33 | 11.33000001 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Outer_r_ref | 11.49 | 11.4899995614 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_X23_B | Outer_pitch_deg | 3.6 | 3.59999999 | 0.0000 | 0.0000 | True | published_variant |  |
| L26_NEW | Norma_r_ref | 5.56 | 5.5599993520 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Norma_pitch_deg | 14.86 | 14.85999996 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Perseus_r_ref | 6.06 | 6.0599983463 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Perseus_pitch_deg | 9.48 | 9.48000001 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Centaurus_r_ref | 5.31 | 5.3099999226 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Centaurus_pitch_deg | 12.52 | 12.51999992 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Sagittarius_r_ref | 6.17 | 6.1699999535 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Sagittarius_pitch_deg | 2.0 | 2.00000000 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Carina_r_ref | 8.1 | 8.0999998033 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Carina_pitch_deg | 18.09 | 18.09000001 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Local_r_ref | 7.77 | 7.7699998830 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Local_pitch_deg | 13.56 | 13.56000004 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Outer_r_ref | 11.27 | 11.2699998299 | 0.0000 | 0.0000 | True | parameters_verified |  |
| L26_NEW | Outer_pitch_deg | 5.33 | 5.33000000 | 0.0000 | 0.0000 | True | parameters_verified |  |
| V95 | Scutum_radial_bounds | [3.0, 13.0] | [3.0013, 13.0000] | 0.0013 | 0.0100 | True | consistent_with_published_geometry | DOI 10.1086/176470 verified (Markarian 1066 typo in SpiralMap docs avoided). |
| V95 | 3-kpc_radial_bounds | [3.0, 13.0] | [3.0013, 13.0000] | 0.0013 | 0.0100 | True | consistent_with_published_geometry | DOI 10.1086/176470 verified (Markarian 1066 typo in SpiralMap docs avoided). |
| V95 | Perseus_radial_bounds | [3.0, 13.0] | [3.0013, 13.0000] | 0.0013 | 0.0100 | True | consistent_with_published_geometry | DOI 10.1086/176470 verified (Markarian 1066 typo in SpiralMap docs avoided). |
| V95 | Sagittarius_radial_bounds | [3.0, 13.0] | [3.0013, 13.0000] | 0.0013 | 0.0100 | True | consistent_with_published_geometry | DOI 10.1086/176470 verified (Markarian 1066 typo in SpiralMap docs avoided). |
| D00_NIR | main_arms_only_count | 2 | 2 | 0.0000 | 0.0000 | True | consistent_with_published_geometry | Phase-shifted dust interarms 3 and 4 strictly excluded. |
| LEM22 | segment_count | 18 | 18 | 0.0000 | 0.0000 | True | consistent_with_published_geometry |  |
| LEM22 | Group_4_endpoints_kpc | (5.4257, 4.6026) | (5.42566, 4.60259) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=4.997 vs exp(a*th_ref+b)=4.997 |
| LEM22 | Group_21_endpoints_kpc | (5.2671, 4.9937) | (5.26713, 4.99374) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=5.129 vs exp(a*th_ref+b)=5.129 |
| LEM22 | Group_22_endpoints_kpc | (4.4269, 7.0005) | (4.42690, 7.00045) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=5.568 vs exp(a*th_ref+b)=5.568 |
| LEM22 | Group_16_endpoints_kpc | (5.8337, 6.8477) | (5.83369, 6.84767) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=6.321 vs exp(a*th_ref+b)=6.321 |
| LEM22 | Group_9_endpoints_kpc | (6.5699, 6.8497) | (6.56991, 6.84969) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=6.708 vs exp(a*th_ref+b)=6.708 |
| LEM22 | Group_0_endpoints_kpc | (8.4966, 5.4854) | (8.49663, 5.48540) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=6.827 vs exp(a*th_ref+b)=6.827 |
| LEM22 | Group_18_endpoints_kpc | (7.3724, 8.0586) | (7.37238, 8.05859) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=7.708 vs exp(a*th_ref+b)=7.708 |
| LEM22 | Group_23_endpoints_kpc | (7.9653, 8.5593) | (7.96530, 8.55927) | 0.0000 | 0.0001 | True | consistent_with_published_geometry | Table 4 r_ref=8.257 vs exp(a*th_ref+b)=8.257 |

*(showing first 100 of 111 rows)*
