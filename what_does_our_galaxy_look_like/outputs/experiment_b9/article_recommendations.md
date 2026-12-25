# Experiment B9 — Editorial Verdicts & Article Recommendations

Per Section 16, each existing scientific claim is assigned an explicit validation outcome. **No edits were made to `article.md` or article figures during Experiment B9.**

| article_claim | outcome | required_action |
| --- | --- | --- |
| Our B7/B8 reconstructions accurately implement the original peer-reviewed models (L06, HH14, S24, D25 + 8 B8 models) | Confirmed | Retain existing code, figures, and numerical benchmarks (138/138 independent checks passed; B7 vs. independent < 0.03 pc). |
| Gaia DR4 distance revisions shift Cepheids slightly farther from most published fitted arms over their respective supported domains | Confirmed | Retain existing text and figures; direction holds across all original published & SpiralMap variants. |
| Outer-disk N=53 test (Fig. 5C): DR4 favors Drimmel (−25 pc, compatible with 0) over Hou & Han H II (+122 pc) and combined (+138 pc) | Confirmed with qualification | Retain Figure 5C and main conclusion (robust across ALL published & SpiralMap HH14 variants: +81 to +184 pc), and add one concise sentence noting that Gaia DR4 Fig. 22 displays curves consistent with constant-pitch logarithmic spirals extending across all Galactic azimuths, differing in both parameterization and spatial extent from the original prescriptions. |
| Reid (2019) vs. Xu (2023) common-domain benchmark (N=515): DR4 does not resolve competing global spiral-arm connectivity | Confirmed | Retain unchanged (neither model appears in Gaia Fig. 22; exact 562/593 and 419/466 pc reproduced). |
| Origin of the +0.50 kpc outward offset of Drimmel (2025) Scutum-Centaurus in Gaia Fig. 22 (r(0)=5.26 vs. exp(1.56)=4.76 kpc) | Unresolved | Document transparently in the B9 report pending availability of Gaia's Fig. 22 plotting script; zero impact on outer-disk conclusions. |

## Recommended single-sentence methodological qualification (optional, preserves 15-minute budget)
> *Our quantitative comparisons use the original published spiral-arm equations and fitting intervals, whereas the curves in Gaia Collaboration et al. (2026, Fig. 22) are consistent with constant-pitch logarithmic spirals extending across all Galactic azimuths; both parameterization and spatial extent affect outer-disk residuals (documented in Experiment B9 on GitHub).*

## Stopping-point decision
Zero demonstrable implementation errors were found in Experiments A–B8. Experiment B9 concludes numerical methodological development.
