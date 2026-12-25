# Experiment B8 — Lin et al. (2026a) Table 1 & B6/B7 Non-Regression Benchmarks

## Provenance note on Lin et al. (2026a) Table 2
Table 2 (985 Cepheids) is not embedded in `arXiv:2609.34208` and VizieR `J/ApJL/1009/L33` returned 404. It is flagged `unavailable_pending_mrt`. Approximations built from Skowron (2025) (`Age<100 Myr`, N=1000 & N=983) are reported explicitly without claiming exact row-by-row identity.

## Published discrepancy preserved verbatim
- **Lin et al. (2026a) `R19` `f_sup` (all 985):** Table 1 prints **`0.48`**, whereas Section 3.1 prose prints **`0.44`**. No calculation was tuned to force agreement with either value.

## B6 / B7 numerical non-regression benchmarks
| benchmark | expected | measured | abs_diff | tolerance | n | passed |
| --- | --- | --- | --- | --- | --- | --- |
| B6_Q1_S25_R19_pc | 457.8400 | 457.8418 | 0.0018 | 0.1500 | 353 | True |
| B6_Q1_S25_X23_maser_pc | 427.2200 | 427.2154 | 0.0046 | 0.1500 | 353 | True |
| B6_Q1_DR4_R19_pc | 508.4300 | 508.4331 | 0.0031 | 0.1500 | 353 | True |
| B6_Q1_DR4_X23_maser_pc | 481.4600 | 481.4600 | 0.0000 | 0.1500 | 353 | True |
| B7_RX_COMMON_N | 515.0000 | 515.0000 | 0.0000 | 0.0000 | 515 | True |
| B7_RX_S25_R19_pc | 562.2000 | 562.1761 | 0.0239 | 0.2000 | 515 | True |
| B7_RX_S25_X23_pc | 418.9000 | 418.9387 | 0.0387 | 0.2000 | 515 | True |
| B7_RX_DR4_R19_pc | 592.7000 | 592.6823 | 0.0177 | 0.2000 | 515 | True |
| B7_RX_DR4_X23_pc | 465.5000 | 465.5053 | 0.0053 | 0.2000 | 515 | True |
| B7_D25_HH14_10_20_N | 53.0000 | 53.0000 | 0.0000 | 0.0000 | 53 | True |
| B7_D25_10_20_DELTA_pc | -24.7000 | -24.7084 | 0.0084 | 0.2000 | 53 | True |
| B7_HH14_HII_10_20_DELTA_pc | 122.0000 | 121.9896 | 0.0104 | 0.2000 | 53 | True |
| B7_HH14_MULTI_10_20_DELTA_pc | 138.4000 | 138.3699 | 0.0301 | 0.2000 | 53 | True |
| B7_ALL_GAIA_5_N | 29.0000 | 29.0000 | 0.0000 | 0.0000 | 29 | True |
| B7_ALL_GAIA_5_10_20_N | 18.0000 | 18.0000 | 0.0000 | 0.0000 | 18 | True |
| B7_ALL_EXTENDED_7_N | 23.0000 | 23.0000 | 0.0000 | 0.0000 | 23 | True |
| B7_ALL_EXTENDED_7_10_20_N | 14.0000 | 14.0000 | 0.0000 | 0.0000 | 14 | True |

## Lin et al. (2026a) Table 1 reproduction summary (all-ages)
Note: When restricted strictly to un-extrapolated `lin_major` arcs, `R19` stops at β = −23°, inflating `d_med` to ~1.58 kpc and `f_sup` to ~0.87. Using full-disk `published_extended` (A7) curves brings all three models into close agreement with Table 1 (`R19`: 0.40 kpc / `f_sup=0.55`; `X23`: 0.48 kpc / `0.71`; `L26_NEW`: 0.40 kpc / `0.72`).

| sample_label | model_id | segment_mode | n_stars | d_med_kpc | pub_d_med_kpc | delta_med | pub_delta_med | f_sup | pub_f_sup_table1 | score_S | pub_score_S |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S25_SELECTED_983 | R19 | lin_major | 983 | 1.5782 | 0.4600 | 4.5155 | 0.9000 | 0.8738 | 0.4800 | 4.6417 | 1.4000 |
| S25_SELECTED_983 | R19 | published_extended | 983 | 0.4009 | 0.4600 | 1.1042 | 0.9000 | 0.5530 | 0.4800 | 1.5512 | 1.4000 |
| S25_SELECTED_983 | X23 | lin_major | 983 | 0.7436 | 0.4700 | 1.7875 | 1.0000 | 0.7259 | 0.6400 | 2.0616 | 1.3000 |
| S25_SELECTED_983 | X23 | published_extended | 983 | 0.4763 | 0.4700 | — | 1.0000 | 0.7047 | 0.6400 | — | 1.3000 |
| S25_SELECTED_983 | L26_NEW | lin_major | 983 | 0.4027 | 0.4200 | 0.8692 | 0.9000 | 0.7197 | 0.6600 | 1.1495 | 1.2000 |
| L26_APPROX_1000 | R19 | lin_major | 1000 | 1.5691 | 0.4600 | 4.4629 | 0.9000 | 0.8988 | 0.4800 | 4.5641 | 1.4000 |
| L26_APPROX_1000 | R19 | published_extended | 1000 | 0.4016 | 0.4600 | 1.1118 | 0.9000 | 0.5679 | 0.4800 | 1.5440 | 1.4000 |
| L26_APPROX_1000 | X23 | lin_major | 1000 | 0.7423 | 0.4700 | 1.7870 | 1.0000 | 0.7392 | 0.6400 | 2.0479 | 1.3000 |
| L26_APPROX_1000 | X23 | published_extended | 1000 | 0.4802 | 0.4700 | — | 1.0000 | 0.7155 | 0.6400 | — | 1.3000 |
| L26_APPROX_1000 | L26_NEW | lin_major | 1000 | 0.4070 | 0.4200 | 0.8735 | 0.9000 | 0.7221 | 0.6600 | 1.1514 | 1.2000 |
| B6_S25_789 | R19 | lin_major | 789 | 1.1727 | 0.4600 | 3.1595 | 0.9000 | 0.8138 | 0.4800 | 3.3458 | 1.4000 |
| B6_DR4_789 | R19 | lin_major | 789 | 1.4585 | 0.4600 | 2.9589 | 0.9000 | 0.8299 | 0.4800 | 3.1290 | 1.4000 |
| B6_S25_789 | R19 | published_extended | 789 | 0.3995 | 0.4600 | 1.1277 | 0.9000 | 0.4884 | 0.4800 | 1.6393 | 1.4000 |
| B6_DR4_789 | R19 | published_extended | 789 | 0.4508 | 0.4600 | 0.8626 | 0.9000 | 0.4790 | 0.4800 | 1.3836 | 1.4000 |
| B6_S25_789 | X23 | lin_major | 789 | 0.6136 | 0.4700 | 1.5382 | 1.0000 | 0.7003 | 0.6400 | 1.8379 | 1.3000 |
| B6_DR4_789 | X23 | lin_major | 789 | 0.7098 | 0.4700 | 1.4087 | 1.0000 | 0.6807 | 0.6400 | 1.7280 | 1.3000 |
| B6_S25_789 | X23 | published_extended | 789 | 0.4486 | 0.4700 | — | 1.0000 | 0.6400 | 0.6400 | — | 1.3000 |
| B6_DR4_789 | X23 | published_extended | 789 | 0.5023 | 0.4700 | — | 1.0000 | 0.6165 | 0.6400 | — | 1.3000 |
| B6_S25_789 | L26_NEW | lin_major | 789 | 0.4108 | 0.4200 | 0.8385 | 0.9000 | 0.6339 | 0.6600 | 1.2046 | 1.2000 |
| B6_DR4_789 | L26_NEW | lin_major | 789 | 0.4811 | 0.4200 | 0.7867 | 0.9000 | 0.6403 | 0.6600 | 1.1465 | 1.2000 |

## Exact segment vs. nearest-vertex distance precision check (789 DR4 positions)
| model_id | median_abs_diff_pc | p99_abs_diff_pc | max_abs_diff_pc |
| --- | --- | --- | --- |
| L06 | 0.0005 | 0.0622 | 2.4126 |
| HH14_HII | 0.0021 | 0.1432 | 1.2298 |
| HH14_MULTI | 0.0021 | 0.0959 | 0.8043 |
| R19 | 0.0000 | 0.0942 | 0.7162 |
| X23 | 0.0005 | 0.0960 | 2.0434 |
| S24 | 0.0006 | 0.0275 | 0.0752 |
| D25 | 0.0000 | 0.0396 | 0.3929 |
| TC93 | 0.0018 | 0.1540 | 1.9616 |
| CG21 | 0.0011 | 0.1181 | 3.3529 |
| L26_NEW | 0.0028 | 0.2140 | 1.9336 |
| L26_R19_A | 0.0023 | 0.1663 | 2.3317 |
| L26_R19_B | 0.0022 | 0.2948 | 1.9923 |
| L26_X23_A | 0.0030 | 0.1715 | 0.8921 |
| L26_X23_B | 0.0034 | 0.2971 | 1.3602 |
| V95 | 0.0027 | 0.1691 | 0.8334 |
| D00_NIR | 0.0009 | 0.1351 | 0.3783 |
| LEM22 | 0.0010 | 0.1925 | 1.7686 |
