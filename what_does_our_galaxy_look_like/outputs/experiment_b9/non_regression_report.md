# Experiment B9 — Non-Regression & Baseline Integrity Report

- **Baseline Git HEAD:** `92ea5ff40fff04852593e99c3e322122c686e26e`
- **Existing files checked:** `429`
- **Exact SHA-256 matches:** **`429/429`**
- **Existing files modified:** **`0`**
- **Existing files deleted:** **`0`**
- **Existing B6/B7/B8 numerical benchmarks passed:** **`17/17`**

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
