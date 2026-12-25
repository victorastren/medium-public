# Experiment B5 — Far-Side Maser Constraints on Spiral-Arm Connectivity

## 1. Data Acquisition & Cross-Matching
- **Primary source**: Lin, Z. H., Xu, Y., Reid, M., Li, J. J., & Bian, S. B. (2026). ApJS, 287, 31. (`arXiv:2609.34219`, DOI `10.3847/1538-4365/aead92`). Tables 1, 2, 3, A2, and B1 extracted verbatim from the arXiv e-print LaTeX source (`draft_en_vr2.tex`).
- **Table 1 / A2 / 2**: `8` newly measured masers (`7` far-side + foreground `G025.65+01.05`, retained in catalog and excluded from junction statistics).
- **Table B1**: `41` records (`20` Sagittarius + `21` Perseus; `7` newly reported in Lin et al. 2026).
- **Deduplicated analytical samples** (harmonized `R☉ = 8.122 kpc`):
  - `baseline`: **`204`** Xu et al. (2023) masers
  - `updated`: **`212`** Xu + Lin (2026) Table 1
  - `expanded`: **`219`** Updated + Table B1 compilation
- **Cross-match flags**: `3` nearby pairs in `(0.05°, 0.20°]` flagged for manual review.

## 2. Updated Coverage of the Nominal Xu Perseus–Sagittarius Junction
Nominal junction (from Experiment A7): `β = 157.76°`, `R_native = 5.93 kpc`, `X = 2.24 kpc`, `Y = -5.52 kpc`, `d = 13.82 kpc`, `l = 9.34°`.

| Sample | N | ≤0.5 kpc | ≤1.0 kpc | ≤1.5 kpc | ≤2.0 kpc | ≤3.0 kpc |
|---|---:|---:|---:|---:|---:|---:|
| `Xu2023_baseline_204` | 204 | 0 | 0 | 0 | 0 | 1 |
| `Lin2026_new_7_far_side` | 7 | 0 | 0 | 1 | 2 | 5 |
| `Updated_Xu_plus_Lin` | 212 | 0 | 0 | 1 | 2 | 6 |
| `Expanded_plus_TableB1` | 219 | 0 | 0 | 1 | 2 | 9 |
| `Cepheids_lt100Myr_Qlt5_983` | 983 | 0 | 0 | 0 | 2 | 5 |
| `Cepheids_lt100Myr_all_1000` | 1000 | 0 | 1 | 1 | 3 | 6 |

## 3. New Far-Side Masers: Separations & Distance Scenarios (`S1` / `S2` / `S3`)
Monte Carlo propagation: **`10,000`** positive-truncated Gaussian draws (seed `20260929`).

| Source | `S1` nom (kpc) | `S1` med [16–84%] | `S2` 3DKD med | `S3` plx-only EDSD(2 kpc) | `P(≤1.5 kpc)` (`S1`) | `P(≤2.0 kpc)` (`S1`) | Pref / Alt arm (prob) |
|---|---:|---:|---:|---:|---:|---:|---|
| `G011.90-00.10` | 1.11 | 1.21 [0.69–2.12] | 1.01 | 6.33 | 0.64 | 0.81 | Sagittarius (0.58) / Perseus (0.41) |
| `G015.09+00.19` | 1.93 | 1.99 [1.45–3.09] | 1.92 | 4.00 | 0.21 | 0.50 | Perseus (0.56) / Sagittarius (0.41) |
| `G019.27+00.35` | 2.42 | 2.47 [2.39–2.71] | 2.49 | 2.81 | 0.00 | 0.00 | Perseus (0.54) / Outer (0.28) |
| `G018.74-00.23` | 2.43 | 2.43 [2.28–2.75] | 2.42 | 2.86 | 0.00 | 0.00 | Sagittarius (0.59) / Perseus (0.39) |
| `G019.61-00.13` | 2.95 | 2.95 [2.56–3.59] | 3.03 | 4.91 | 0.00 | 0.00 | Sagittarius (0.84) / Perseus (0.12) |
| `G027.87-00.24` | 4.41 | 4.45 [4.40–4.65] | 4.43 | 5.26 | 0.00 | 0.00 | Perseus (0.80) / Sagittarius (0.12) |
| `G030.32+00.07` | 5.09 | 5.10 [4.97–5.37] | 5.11 | 5.23 | 0.00 | 0.00 | Sagittarius (0.73) / Perseus (0.27) |

## 4. Secondary Diagnostic: Table 3 Updated Local Fits (Lin et al. 2026)
- Radial separation (Perseus − Sagittarius): `β=22°` → **`3.87 kpc`**, `β=40°` → **`3.37 kpc`**, `β=70°` → **`2.60 kpc`**.
- Extrapolated nominal intersection (single constant pitch): `β = 203.1°`, `R_native = 5.52 kpc`, `d = 13.40 kpc`, `l = 350.69°`.
- *Illustrative MC sensitivity (independent params; covariance unavailable)*: `8226` / `10000` draws in `[60°, 270°]`, median `β = 192.9°`.

## 5. Methodological Precautions
- Adopted distances (S1) combine VLBI parallax with 3DKD kinematic constraints (V_LSR, mu_l*, mu_b, w_kin=0.85, sigma_disp=10 km/s); they are not purely geometric.
- S3 parallax-only analysis evaluates the exact measurement likelihood L(d) without inverting noisy parallaxes, reporting sensitivity to both EDSD (L=2 kpc) and uniform distance priors.
- Lin Table 2 association probabilities use Reid et al. (2019) arm prescriptions as priors and cannot serve as independent Bayesian evidence comparing Reid vs. Xu.
- Shorter distances to extended spiral arms naturally occur for longer/denser networks; Table 2 fitting domains and extended networks are reported separately.
