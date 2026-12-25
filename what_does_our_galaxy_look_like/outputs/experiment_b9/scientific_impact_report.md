# Experiment B9 — Scientific Impact on Experiments B7 and B8

Evaluated on the exact preserved 789-Cepheid paired sample (10,000 paired bootstrap draws with identical resampled indices across variants, plus separate 400-draw propagation of Figure 22 radial digitization uncertainty).

## 1. Mandatory Benchmark 11.1 — Outer-disk common sample (N = 53, 10–20 kpc S25)
- **All original published & SpiralMap variants confirm Figure 5C unambiguously:**
  - `D25`: **`−24.7` to `−30.2 pc`** (95% CI always spans zero).
  - `HH14_HII`: **`+122.0` to `+136.3 pc`** (95% CI always strictly `> 0`).
  - `HH14_MULTI`: **`+80.7` to `+184.3 pc`** (95% CI always strictly `> 0`).
- **Effect of substituting digitized Gaia Figure 22 curves (parameterization and 360° extent changed simultaneously):**
  - `D25` point estimate reverses sign from `−24.7 pc` to **`+11.3 pc`** (`[−52.7, +80.2]`, `δ_M = +36.0 pc`, `dig_std = 10.9 pc`), although its 95% CI remains compatible with zero.
  - `HH14_HII` reverses sign from `+122.0 pc` to **`−45.5 pc`** (`[−197.0, +50.7]`, `δ_M = −167.5 pc`, `dig_std = 5.4 pc`).
  - `HH14_MULTI` reverses sign from `+138.3 pc` to **`−24.1 pc`** (`[−91.2, +70.7]`, `δ_M = −162.4 pc`, `dig_std = 11.6 pc`).
  - **Combined cause:** Both the functional parameterization (constant-pitch logarithmic curves replacing variable-pitch polynomial-logarithmic arms) and the 360° spatial extrapolation beyond Hou & Han's published `θ_end` limits (`475°/500°` and `355°/405°`) change simultaneously. This does **not** overturn our original-model result; it confirms why source precedence #1 (original peer-reviewed prescriptions) must govern quantitative testing.

| model_id | variant | s25_median_kpc | dr4_median_kpc | median_paired_delta_kpc | ci95_lo_kpc | ci95_hi_kpc | excludes_zero | delta_M_vs_orig_kpc | dig_std_kpc | material_review_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D25 | B7_B8_EXISTING | 0.7304 | 0.5852 | -0.0247 | -0.0925 | 0.0491 | False | -0.0000 | — | False |
| D25 | ORIGINAL_NATIVE | 0.7304 | 0.5852 | -0.0247 | -0.0925 | 0.0491 | False | 0.0000 | — | False |
| D25 | ORIGINAL_EXTRAP | 0.7304 | 0.5852 | -0.0247 | -0.0925 | 0.0491 | False | 0.0000 | — | False |
| D25 | SPIRALMAP | 0.7236 | 0.6059 | -0.0302 | -0.0963 | 0.0479 | False | -0.0055 | — | False |
| D25 | SPIRALMAP_EXTRAP | 0.7236 | 0.6059 | -0.0302 | -0.0962 | 0.0478 | False | -0.0055 | — | False |
| D25 | GAIA_FIG22 | 0.6764 | 0.6298 | 0.0113 | -0.0527 | 0.0802 | False | 0.0360 | 0.0115 | True |
| HH14_HII | B7_B8_EXISTING | 1.4332 | 1.4775 | 0.1220 | 0.0266 | 0.6284 | True | 0.0000 | — | False |
| HH14_HII | ORIGINAL_NATIVE | 1.4332 | 1.4774 | 0.1220 | 0.0266 | 0.6284 | True | 0.0000 | — | False |
| HH14_HII | ORIGINAL_NO_LOCAL | 1.4332 | 1.4774 | 0.1220 | 0.0266 | 0.6284 | True | 0.0000 | — | False |
| HH14_HII | ORIGINAL_R85 | 1.4141 | 1.5281 | 0.1363 | 0.0237 | 0.5597 | True | 0.0144 | — | False |
| HH14_HII | SPIRALMAP | 1.4543 | 1.4997 | 0.1220 | 0.0266 | 0.6288 | True | 0.0000 | — | False |
| HH14_HII | GAIA_FIG22 | 0.7698 | 0.5803 | -0.0455 | -0.1970 | 0.0507 | False | -0.1675 | 0.0054 | True |
| HH14_MULTI | B7_B8_EXISTING | 0.9376 | 0.9643 | 0.1384 | 0.0409 | 0.6574 | True | 0.0000 | — | False |
| HH14_MULTI | ORIGINAL_NATIVE | 0.9376 | 0.9643 | 0.1383 | 0.0409 | 0.6574 | True | 0.0000 | — | False |
| HH14_MULTI | ORIGINAL_R85 | 0.9852 | 1.0945 | 0.0807 | 0.0139 | 0.5895 | True | -0.0576 | — | True |
| HH14_MULTI | SPIRALMAP | 0.9154 | 0.9646 | 0.1843 | 0.0400 | 0.6574 | True | 0.0459 | — | False |
| HH14_MULTI | GAIA_FIG22 | 0.7021 | 0.6143 | -0.0241 | -0.0912 | 0.0707 | False | -0.1624 | 0.0119 | True |

## 2. Mandatory Benchmark 11.2 & 11.3 — Common-domain intersections & Reid–Xu (N = 515)
- Reid–Xu common domain (`N = 515`): **Reid `562.2 → 592.7 pc`**, **Xu `418.9 → 465.5 pc`** — reproduced exactly and completely unaffected by Gaia Fig. 22.

| common_domain | n_existing | n_reproduced | exact_match | notes |
| --- | --- | --- | --- | --- |
| ALL_GAIA_5 (B7 validated domains) | 29 | 29 | True | Strict intersection of published fitting intervals across L06, HH14_HII, HH14_MULTI, S24, D25. |
| ALL_GAIA_5_10_20 (B7 validated domains) | 18 | 18 | True | Outer-disk 10-20 kpc (S25) subset of 29-star intersection. |
| ALL_EXTENDED_7 (B7 validated domains) | 23 | 23 | True | All seven B7 models (Gaia 5 + R19 + X23). |
| ALL_EXTENDED_7_10_20 (B7 validated domains) | 14 | 14 | True | Outer-disk 10-20 kpc (S25) subset of 23-star intersection. |
| D25_HH14_10_20 (Article Fig. 5C) | 53 | 53 | True | Common outer-disk sample for Drimmel vs. Hou & Han. |
| R19_X23_COMMON (Article Fig. 5D) | 515 | 515 | True | Unchanged; neither model appears in Gaia Fig. 22. |
| PURELY_RADIAL_R_LE_20 (S25 & DR4) | 29 | 784 | False | Purely radial selection (R_GC <= 20 kpc for both S25 & DR4; N=784), NOT guaranteed observational coverage by all five models; contrasts with 29 stars inside all five published fitting domains. |

## 3. Mandatory Benchmark 11.4 — B8 primary ten-model comparison
| model_id | in_gaia_fig22 | n_eligible | b8_s25_med_kpc | b8_dr4_med_kpc | b8_med_paired_delta_kpc | b8_ci95_lo_kpc | b8_ci95_hi_kpc | ind_s25_med_kpc | ind_dr4_med_kpc | ind_med_paired_delta_kpc | diff_ind_minus_b8_pc | fig22_med_paired_delta_kpc | diff_fig22_minus_ind_pc | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L06 | True | 270 | 1.1919 | 1.3033 | 0.0261 | -0.0072 | 0.0717 | 1.2239 | 1.3033 | 0.0224 | -3.6300 | 0.1349 | 112.4900 | In Gaia Fig. 22. |
| HH14_HII | True | 782 | 0.5012 | 0.5584 | 0.0359 | 0.0218 | 0.0474 | 0.5013 | 0.5585 | 0.0359 | 0.0200 | 0.0219 | -13.9900 | In Gaia Fig. 22. |
| HH14_MULTI | True | 782 | 0.4553 | 0.5244 | 0.0375 | 0.0222 | 0.0491 | 0.4553 | 0.5244 | 0.0376 | 0.0200 | 0.0226 | -14.9900 | In Gaia Fig. 22. |
| R19 | False | 515 | 0.5622 | 0.5927 | 0.0151 | 0.0057 | 0.0274 | 0.5622 | 0.5927 | 0.0151 | 0.0000 | — | — | Not in Gaia Fig. 22; audited for provenance. |
| X23 | False | 717 | 0.5338 | 0.6308 | 0.0605 | 0.0452 | 0.0860 | 0.5338 | 0.6308 | 0.0605 | 0.0000 | — | — | Not in Gaia Fig. 22; audited for provenance. |
| S24 | True | 189 | 0.7441 | 0.8401 | 0.0155 | -0.0210 | 0.0588 | 0.7441 | 0.8402 | 0.0155 | 0.0000 | 0.0524 | 36.9800 | In Gaia Fig. 22. |
| D25 | True | 331 | 0.6374 | 0.6630 | 0.0041 | -0.0129 | 0.0165 | 0.6374 | 0.6630 | 0.0041 | -0.0000 | 0.0005 | -3.5800 | Non-independent: calibrated on Skowron (2025) Cepheids. |
| TC93 | False | 668 | 0.6151 | 0.7038 | 0.0162 | 0.0087 | 0.0312 | 0.6151 | 0.7038 | 0.0162 | 0.0000 | — | — | Not in Gaia Fig. 22; audited for provenance. |
| CG21 | False | 545 | 0.4573 | 0.4816 | 0.0182 | 0.0118 | 0.0328 | 0.4573 | 0.4816 | 0.0182 | 0.0000 | — | — | Not in Gaia Fig. 22; audited for provenance. |
| L26_NEW | False | 759 | 0.3951 | 0.4562 | 0.0266 | 0.0145 | 0.0367 | 0.3951 | 0.4562 | 0.0266 | 0.0000 | — | — | Non-independent: calibrated on Skowron (2025) Cepheids. |
