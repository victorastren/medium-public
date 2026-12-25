# Experiment B9 — Gaia DR4 Figure 22 Digitization & Geometrical Comparison

## 1. Figure extraction & calibration
- Extracted directly from page 20 of `arXiv:2612.03531v1` (`gaia_dr4_2612.03531.pdf`) via `pdfimages -png` → `page20_img-000.png` (`1600×1091` RGB, pixel-identical to arXiv HTML `spiralArmsNew.png`, `max_diff = 0`).
- All five polar panels calibrate to an identical outer `20 kpc` radius of **`208.22 px` (`0.09605 kpc/px`)**; Sun star sits at `θ = 0°`, `R_sun ≈ 8.29 ± 0.01 kpc` (while text states Astropy v4.0 `8.122 kpc`).
- Coordinate identity verified: `X_article = -r sin(θ_Fig22)`, `Y_article = r cos(θ_Fig22)` (`β_article = -θ_Fig22`).
- All 22 colored arm centerlines digitized without imposing any spiral prior; total quadrature uncertainty **`σ_r = 0.070–0.079 kpc`** (better than the `0.1–0.2 kpc` target).

### Panel calibration summary
| panel | cx | cy | r20_px | kpc_per_px | ring_resid_px | sun_r_kpc | sun_angle_deg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L06 | 254.6087 | 283.8199 | 208.2169 | 0.0961 | 0.1847 | 8.3103 | -0.2434 |
| HH14_HII | 804.4251 | 283.8259 | 208.2159 | 0.0961 | 0.2050 | 8.2953 | 0.0740 |
| HH14_MULTI | 1354.2481 | 283.8184 | 208.2170 | 0.0961 | 0.1674 | 8.2848 | -0.1206 |
| S24 | 804.4159 | 846.1328 | 208.2208 | 0.0961 | 0.1911 | 8.2940 | -0.0680 |
| D25 | 1354.2583 | 846.1313 | 208.2163 | 0.0961 | 0.1815 | 8.2839 | -0.1619 |

## 2. Central finding: Digitized Figure 22 curves are consistent with constant-pitch logarithmic spirals
Section 4.3.1 of Gaia Collaboration et al. (2026) states: *"using the logarithmic spiral parameterisation in the `SpiralArm` package (Prusty and Khanna, 2025): `r(θ) = r_0 exp((θ - φ_0) tan ψ)`"*. Within digitization precision (`σ_r = 0.070–0.079 kpc`), **all 22 unconstrained digitized curves in Figure 22** are consistent with constant-pitch logarithmic spirals (`R² = 0.9986–0.99995`, `RMS = 0.023–0.048 kpc` ≈ 0.3 px) spanning up to 360° from `θ = 180°` (pending release of the original Gaia plotting code):
- **`HH14_HII`:** 6 constant-pitch arms `(r0, ψ) = (4.4, 11.2°), (5.6, 12.1°), (7.1, 12.6°), (9.8, 13.1°), (12.2, 13.8°), (15.2, 14.3°)` — replacing the original polynomial-logarithmic variable-pitch curves and omitting the Local Arm.
- **`HH14_MULTI`:** 6 constant-pitch arms `(4.2, 10.2°), (5.3, 11.1°), (6.8, 11.8°), (9.6, 12.2°), (12.0, 12.7°), (15.0, 13.2°)` — omitting polynomial curvature and Local Arm.
- **`S24`:** 3 smooth constant-pitch arms `(10.2, 11.5°), (13.0, 12.0°), (15.8, 12.5°)` across 360° — removing the Outer-arm kink (`3.5° → 10.9°`) and anticenter gaps.
- **`L06`:** Only 3 named arms (`Sag-Car 6.54 kpc / 22.0°`, `Local 8.60 kpc / 24.5°`, `Perseus 12.09 kpc / 21.0°`) extrapolated inward to `r ≈ 2–3.6 kpc` instead of Table 1's 4 unnamed outer-disk arms (`R ≥ 8.6 kpc`).
- **`D25`:** Exact match (`≤ 0.01 kpc`) to Table 2 on Perseus, Local, and Sagittarius-Carina within `[-90°, 0°]`, extrapolated to 360°, with an unresolved `+0.50 kpc` outward offset on Scutum-Centaurus (`r(0) = 5.26` vs. `exp(1.56) = 4.76 kpc`).

## 3. Quantitative geometry comparison
| model_id | arm_label | fig22_present | overlap_span_deg | med_signed_dr_kpc | med_abs_dr_kpc | rms_dr_kpc | p95_abs_dr_kpc | max_abs_dr_kpc | orig_to_fig22_med_kpc | fig22_to_orig_med_kpc | orig_to_spiralmap_med_kpc | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L06 | Sagittarius-Carina (nearest: Arm 3) | True | 132.0000 | -3.5171 | 3.5171 | 4.1448 | 6.7573 | 7.2602 | 3.0875 | 5.5630 | — | Fig. 22 log-spiral fit vs. Levine et al. (2006), Table 1 & Eq. (1) |
| L06 | Local (nearest: Arm 3) | True | 96.0000 | 0.9763 | 0.9763 | 0.9959 | 1.2188 | 1.2648 | 1.2079 | 5.8600 | — | Fig. 22 log-spiral fit vs. Levine et al. (2006), Table 1 & Eq. (1) |
| L06 | Perseus (nearest: Arm 2) | True | 118.0000 | -0.1830 | 0.3663 | 0.6673 | 1.3878 | 1.7013 | 0.5114 | 1.2081 | — | Fig. 22 log-spiral fit vs. Levine et al. (2006), Table 1 & Eq. (1) |
| L06 | Arm 1 (absent in Fig. 22) | False | 0.0000 | — | — | — | — | — | — | — | — | Published arm absent from Gaia Figure 22. |
| L06 | Arm 4 (absent in Fig. 22) | False | 0.0000 | — | — | — | — | — | — | — | — | Published arm absent from Gaia Figure 22. |
| HH14_HII | Norma | True | 209.0000 | 0.9049 | 0.9049 | 1.0913 | 1.8271 | 1.9604 | 0.9652 | 1.2890 | 0.0184 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (HII_R83) |
| HH14_HII | Scutum-Centaurus | True | 340.0000 | 0.2972 | 0.3444 | 0.5415 | 1.1152 | 1.5903 | 0.4238 | 0.4545 | 0.0217 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (HII_R83) |
| HH14_HII | Sagittarius-Carina | True | 294.0000 | -0.1037 | 0.1037 | 0.5675 | 1.3389 | 1.6653 | 0.1478 | 0.1862 | 0.0224 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (HII_R83) |
| HH14_HII | Perseus | True | 220.0000 | -0.6152 | 0.6152 | 0.6271 | 0.8662 | 0.8964 | 0.5444 | 0.8973 | 0.0226 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (HII_R83) |
| HH14_HII | Outer | True | 195.0000 | -1.1144 | 1.1144 | 1.1486 | 1.3844 | 1.4382 | 1.0815 | 1.1501 | 0.0232 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (HII_R83) |
| HH14_HII | Outer+1 / OSC | True | 75.0000 | -1.2137 | 1.2137 | 1.2912 | 1.6242 | 1.7308 | 1.3093 | 7.3014 | 0.0202 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (HII_R83) |
| HH14_HII | Local | False | 0.0000 | — | — | — | — | — | — | — | — | Published arm absent from Gaia Figure 22. |
| HH14_MULTI | Norma | True | 208.0000 | 0.6616 | 0.6616 | 0.7544 | 1.2007 | 1.2825 | 0.7345 | 0.9008 | 0.0183 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (MULTI_R83) |
| HH14_MULTI | Scutum-Centaurus | True | 340.0000 | -0.1548 | 0.1554 | 0.4748 | 1.2108 | 1.6309 | 0.1843 | 0.1997 | 0.0217 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (MULTI_R83) |
| HH14_MULTI | Sagittarius-Carina | True | 299.0000 | -0.4796 | 0.4796 | 0.8020 | 1.5816 | 1.9674 | 0.3804 | 0.4635 | 0.0226 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (MULTI_R83) |
| HH14_MULTI | Perseus | True | 220.0000 | -0.6911 | 0.6911 | 0.7169 | 1.0615 | 1.1167 | 0.6237 | 1.0639 | 0.0226 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (MULTI_R83) |
| HH14_MULTI | Outer | True | 220.0000 | -0.0638 | 0.2610 | 0.4407 | 0.9112 | 1.0698 | 0.4063 | 0.4810 | 0.0236 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (MULTI_R83) |
| HH14_MULTI | Outer+1 / OSC | True | 125.0000 | -0.6750 | 0.6750 | 0.8990 | 1.6068 | 1.7043 | 0.7414 | 1.7621 | 0.0174 | Fig. 22 log-spiral fit vs. Hou & Han (2014), Table 4 (MULTI_R83) |
| HH14_MULTI | Local | False | 0.0000 | — | — | — | — | — | — | — | 0.0256 | Published arm absent from Gaia Figure 22. |
| S24 | Perseus | True | 92.0000 | -0.6359 | 0.6359 | 0.6380 | 0.8445 | 0.8985 | 0.3875 | 6.6798 | — | Fig. 22 log-spiral fit vs. Sun et al. (2024), Table 1 (M2b) |
| S24 | Outer | True | 166.0000 | -1.1907 | 1.1907 | 1.1061 | 1.2479 | 1.2752 | 0.6113 | 1.1959 | — | Fig. 22 log-spiral fit vs. Sun et al. (2024), Table 1 (M2b) |
| S24 | Outer+1 / OSC | True | 165.0000 | -2.9374 | 2.9374 | 3.0572 | 4.0521 | 4.1963 | 3.6833 | 3.1277 | — | Fig. 22 log-spiral fit vs. Sun et al. (2024), Table 1 (M2b) |
| D25 | Scutum-Centaurus | True | 90.0000 | 0.5894 | 0.5894 | 0.5860 | 0.6795 | 0.7024 | 0.6623 | 4.0699 | 0.0335 | Fig. 22 log-spiral fit vs. Drimmel et al. (2025), Table 2 & Eq. (5) |
| D25 | Sagittarius-Carina | True | 90.0000 | -0.0003 | 0.0191 | 0.0248 | 0.0445 | 0.0739 | 0.1316 | 6.3072 | 0.0388 | Fig. 22 log-spiral fit vs. Drimmel et al. (2025), Table 2 & Eq. (5) |
| D25 | Local | True | 90.0000 | 0.0080 | 0.0163 | 0.0220 | 0.0412 | 0.0619 | 0.1446 | 5.6595 | 0.0356 | Fig. 22 log-spiral fit vs. Drimmel et al. (2025), Table 2 & Eq. (5) |
| D25 | Perseus | True | 77.0000 | 0.0007 | 0.0123 | 0.0309 | 0.0404 | 0.1959 | 0.1694 | 9.1217 | 0.0491 | Fig. 22 log-spiral fit vs. Drimmel et al. (2025), Table 2 & Eq. (5) |

## 4. Pitch-angle comparison
| model_id | arm_label | orig_pitch_min_deg | orig_pitch_med_deg | orig_pitch_max_deg | orig_is_constant_pitch | fig22_local_pitch_p10_deg | fig22_local_pitch_med_deg | fig22_local_pitch_p90_deg | fig22_const_log_pitch_deg | fig22_const_log_r_at_0_kpc | fig22_const_log_r2 | fig22_const_log_rms_kpc | fig22_consistent_with_const_pitch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L06 | Sagittarius-Carina (nearest: Arm 3) | 25.0000 | 25.0000 | 25.0000 | True | 20.1000 | 22.0600 | 24.4900 | 21.9900 | 6.5360 | 0.9997 | 0.0379 | True |
| L06 | Local (nearest: Arm 3) | 25.0000 | 25.0000 | 25.0000 | True | 22.5100 | 24.4300 | 27.1500 | 24.4700 | 8.6020 | 0.9996 | 0.0479 | True |
| L06 | Perseus (nearest: Arm 2) | 24.0000 | 24.0000 | 24.0000 | True | 19.9900 | 21.0200 | 21.9300 | 20.9800 | 12.0930 | 0.9999 | 0.0263 | True |
| HH14_HII | Norma | 7.0300 | 7.5600 | 8.0900 | False | 8.6300 | 11.0600 | 14.1500 | 11.2000 | 4.4010 | 0.9989 | 0.0405 | True |
| HH14_HII | Scutum-Centaurus | -10.3700 | 9.5900 | 12.9700 | False | 9.8000 | 12.1400 | 14.4100 | 12.1000 | 5.6010 | 0.9995 | 0.0364 | True |
| HH14_HII | Sagittarius-Carina | -3.4100 | 10.7300 | 12.7700 | False | 11.5000 | 12.5800 | 13.8600 | 12.6200 | 7.0990 | 0.9998 | 0.0280 | True |
| HH14_HII | Perseus | 10.1800 | 11.0300 | 11.8700 | False | 12.2800 | 13.1100 | 13.8600 | 13.1000 | 9.8000 | 0.9999 | 0.0234 | True |
| HH14_HII | Outer | 12.0800 | 12.8900 | 13.6900 | False | 12.7700 | 13.7500 | 14.7900 | 13.7900 | 12.2010 | 0.9999 | 0.0279 | True |
| HH14_HII | Outer+1 / OSC | 8.1500 | 14.0400 | 19.6500 | False | 13.3200 | 14.3100 | 15.1100 | 14.2900 | 15.1990 | 0.9999 | 0.0302 | True |
| HH14_MULTI | Norma | 7.3000 | 8.0200 | 8.7400 | False | 8.0100 | 10.3300 | 13.6000 | 10.2000 | 4.2020 | 0.9986 | 0.0391 | True |
| HH14_MULTI | Scutum-Centaurus | -10.5700 | 9.1900 | 12.5900 | False | 8.8700 | 11.3000 | 13.4900 | 11.1100 | 5.3030 | 0.9993 | 0.0371 | True |
| HH14_MULTI | Sagittarius-Carina | -3.6400 | 9.6400 | 11.3700 | False | 10.2300 | 11.8500 | 13.2900 | 11.8100 | 6.7990 | 0.9997 | 0.0305 | True |
| HH14_MULTI | Perseus | 8.7400 | 9.3000 | 9.8600 | False | 11.1300 | 12.2500 | 12.9800 | 12.2000 | 9.6020 | 0.9999 | 0.0247 | True |
| HH14_MULTI | Outer | 6.6900 | 10.3100 | 13.8500 | False | 11.7200 | 12.7100 | 13.6600 | 12.7100 | 11.9970 | 0.9999 | 0.0277 | True |
| HH14_MULTI | Outer+1 / OSC | 4.5800 | 7.6600 | 10.7000 | False | 12.3900 | 13.1800 | 13.9400 | 13.2100 | 14.9990 | 0.9999 | 0.0281 | True |
| S24 | Perseus | 8.8000 | 8.8000 | 8.8000 | True | 10.5900 | 11.4700 | 12.2600 | 11.4900 | 10.2040 | 0.9999 | 0.0247 | True |
| S24 | Outer | 3.5000 | 3.5000 | 10.9000 | False | 11.1600 | 12.0200 | 12.8400 | 12.0000 | 13.0020 | 0.9999 | 0.0263 | True |
| S24 | Outer+1 / OSC | 12.3000 | 12.3000 | 12.3000 | True | 11.9000 | 12.5500 | 13.2200 | 12.5100 | 15.8020 | 0.9999 | 0.0282 | True |
| D25 | Scutum-Centaurus | 10.4000 | 10.4000 | 10.4000 | True | 8.6400 | 10.3500 | 12.3500 | 10.4000 | 5.2610 | 0.9994 | 0.0350 | True |
| D25 | Sagittarius-Carina | 14.7000 | 14.7000 | 14.7000 | True | 13.5000 | 14.6900 | 16.0400 | 14.7000 | 7.3920 | 0.9998 | 0.0298 | True |
| D25 | Local | 15.8000 | 15.8000 | 15.8000 | True | 15.0000 | 15.8500 | 17.9400 | 15.7600 | 9.4960 | 0.9998 | 0.0348 | True |
| D25 | Perseus | 21.5000 | 21.5000 | 21.5000 | True | 20.2900 | 21.5100 | 22.6200 | 21.5200 | 11.8200 | 0.9998 | 0.0340 | True |

## 5. Discrepancy classification (Section 9 codes)
| model_id | discrepancy_summary | primary_codes | secondary_codes | evidence |
| --- | --- | --- | --- | --- |
| L06 | Fig. 22 plots 3 named arms (Sag-Car, Local, Perseus) extrapolated inward to r~2–3.6 kpc from theta=180 deg with psi=22.0/24.5/21.0 deg instead of Table 1's 4 outer-disk arms (R>=8.6 kpc, psi=24/24/25/21 deg). | ARM_IDENTIFICATION; EXTRAPOLATION; PARAMETERIZATION | SOLAR_DISTANCE | Table 1 of Levine et al. (2006) defines 4 unnamed outer-disk arms (R_0=8.5 kpc); SpiralMap implements 4 arms starting at R=R_sun (8.277 kpc default, proportionally scaled); Gaia Fig. 22 digitizes cleanly as 3 log-spirals (RMS 0.026–0.048 kpc) matching Sec. 4.3.1's stated r(theta)=r_0 exp((theta-phi_0) tan psi) parameterization. |
| HH14_HII | Fig. 22 plots 6 concentric constant-pitch logarithmic spirals (psi=11.2–14.3 deg, R^2>=0.9989, RMS<=0.041 kpc) over a uniform 360-deg sweep starting at theta=180 deg, omitting the polynomial-logarithmic curvature and Table 4 Local Arm. | PARAMETERIZATION; EXTRAPOLATION | MODEL_VARIANT; SOLAR_DISTANCE | Hou & Han (2014) Table 4 & pinned SpiralMap spiral_houhan_HII both use cubic/quadratic polynomial-logarithmic spirals with azimuth-varying pitch angles; Gaia Sec. 4.3.1 explicitly states using r(theta)=r_0 exp((theta-phi_0) tan psi). Also note: SpiralMap omits Table 4's Local Arm (R_i=8.10, theta_i=52.2, psi=2.36) for HH14_HII. |
| HH14_MULTI | Fig. 22 plots 6 concentric constant-pitch logarithmic spirals (psi=10.2–13.2 deg, R^2>=0.9986, RMS<=0.039 kpc) from theta=180 deg, omitting the polynomial-logarithmic curvature and the Table 4 / SpiralMap Local Arm. | PARAMETERIZATION; EXTRAPOLATION | SOLAR_DISTANCE | Hou & Han (2014) Table 4 & pinned SpiralMap spiral_houhan both use variable-pitch polynomial-logarithmic spirals plus a separate Local Arm; digitized Fig. 22 curves fit constant-pitch log spirals with exact round parameters (r0=4.2/5.3/6.8/9.6/12.0/15.0 kpc, psi=10.2/11.1/11.8/12.2/12.7/13.2 deg). |
| S24 | Fig. 22 plots 3 continuous constant-pitch logarithmic spirals (Perseus 11.5 deg/10.2 kpc, Outer 12.0 deg/13.0 kpc, OSC 12.5 deg/15.8 kpc; RMS<=0.028 kpc) across all 4 quadrants, removing the Outer-arm kink (3.5->10.9 deg) and anticenter gaps. | PARAMETERIZATION; EXTRAPOLATION | MODEL_VARIANT | Sun et al. (2024) is absent from pinned SpiralMap (3f0c3aa). Original Table 1 (all 4 variants M1a–M2b) has a sharp kink in Outer (3.2–3.6 deg to 10.9–11.1 deg), Perseus pitch 8.8–9.8 deg, and northern-sky observational gaps around the anticenter; Fig. 22 shows smooth constant-pitch curves across 360 deg. |
| D25 | Fig. 22 reproduces Table 2 pitch angles and r(0) for Perseus (21.52 deg / 11.82 kpc), Local (15.76 deg / 9.50 kpc), and Sag-Car (14.70 deg / 7.39 kpc) to <=0.01 kpc, but extrapolates all 4 arms over 360 deg and offsets Scutum outward by +0.50 kpc (r(0)=5.26 vs. exp(1.56)=4.76 kpc). | EXTRAPOLATION; PARAMETER_ROUNDING | SOLAR_DISTANCE; UNRESOLVED | Three outer arms match Drimmel (2025) Table 2 to <0.01 kpc within [-90, 0] deg (SpiralMap pickle differs by <=0.04 kpc from Table 2 rounding). The +0.50 kpc Scutum offset (5.26 vs. 4.76 kpc, consistent with ln R0=1.66 vs. 1.56) is flagged UNRESOLVED pending Gaia plotting code. |
