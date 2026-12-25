# Experiment B8 — Executive Summary

- **Models evaluated:** 10 primary (`7 B7 + TC93, CG21, L26_NEW`) + 4 Lin (2026a) age variants + 3 historical benchmarks (`V95, D00_NIR, LEM22`).
- **Validation:** 111/111 checks passed.
- **B6/B7 numerical non-regression:** 17/17 passed.
- **Baseline SHA-256 integrity:** 296/296 exact matches.
- **Diagnostic PNGs generated:** 16 (300 dpi, 2400 px wide).

## Primary 10-model summary (model-specific joint domains; NOT a global ranking)
| model_id | n_eligible | s25_median_kpc | dr4_median_kpc | median_paired_delta_r_kpc | f_sup_s25_all789 | f_sup_dr4_all789 |
| --- | --- | --- | --- | --- | --- | --- |
| L26_NEW | 759 | 0.3951 | 0.4562 | 0.0266 | 0.6339 | 0.6403 |
| CG21 | 545 | 0.4573 | 0.4816 | 0.0182 | 0.7999 | 0.8923 |
| HH14_MULTI | 782 | 0.4553 | 0.5244 | 0.0375 | 0.4927 | 0.4804 |
| HH14_HII | 782 | 0.5012 | 0.5584 | 0.0359 | 0.4474 | 0.4518 |
| R19 | 515 | 0.5622 | 0.5927 | 0.0151 | 0.7418 | 0.7183 |
| X23 | 717 | 0.5338 | 0.6308 | 0.0605 | 0.7003 | 0.6807 |
| D25 | 331 | 0.6374 | 0.6630 | 0.0041 | 0.5580 | 0.6163 |
| TC93 | 668 | 0.6151 | 0.7038 | 0.0162 | 0.6046 | 0.6309 |
| S24 | 189 | 0.7441 | 0.8401 | 0.0155 | 0.3875 | 0.4025 |
| L06 | 270 | 1.1919 | 1.3033 | 0.0261 | 0.3846 | 0.4961 |

## Paired distance changes & 95% bootstrap CIs (10,000 draws)
| model_id | n_eligible | median_paired_delta_kpc | ci95_lo_kpc | ci95_hi_kpc | boot_p_two_sided | stat_sig_p05 |
| --- | --- | --- | --- | --- | --- | --- |
| L06 | 270 | 0.0261 | -0.0072 | 0.0717 | 0.2010 | False |
| HH14_HII | 782 | 0.0359 | 0.0218 | 0.0474 | 0.0000 | True |
| HH14_MULTI | 782 | 0.0375 | 0.0222 | 0.0491 | 0.0000 | True |
| R19 | 515 | 0.0151 | 0.0057 | 0.0274 | 0.0020 | True |
| X23 | 717 | 0.0605 | 0.0452 | 0.0860 | 0.0000 | True |
| S24 | 189 | 0.0155 | -0.0210 | 0.0588 | 0.6218 | False |
| D25 | 331 | 0.0041 | -0.0129 | 0.0165 | 0.5504 | False |
| TC93 | 668 | 0.0162 | 0.0087 | 0.0312 | 0.0000 | True |
| CG21 | 545 | 0.0182 | 0.0118 | 0.0328 | 0.0002 | True |
| L26_NEW | 759 | 0.0266 | 0.0145 | 0.0367 | 0.0000 | True |

## Key scientific takeaways
1. Adding `TC93`, `CG21`, and `L26_NEW` confirms that Gaia DR4 distance recalculations generally shift Cepheids slightly **farther** from most published fitted arms over their respective domains, though not all shifts exclude zero.
2. Sparse pairwise common support across 10 models (`ALL_PRIMARY_10` / `ALL_PRIMARY_10_10_20`) confirms why global rankings across unequal domains are methodologically invalid.
3. `L26_NEW` shows small residuals and high `f_sup`, which is expected because it was calibrated directly on Skowron (2025) 20–60 Myr Cepheids (in-sample, not independent).
4. Outer-disk common-sample comparison (`D25 ∩ HH14`, `n=53`) reproduces B7 exactly (`D25 −24.7 pc`, `HH14_HII +122.0 pc`, `HH14_MULTI +138.4 pc`).
