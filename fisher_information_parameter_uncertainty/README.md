# Fisher Information and Parameter Uncertainty in Nonlinear Models

This directory contains the standalone Python codebase, processed quarterly datasets, unit tests, and visualization suite supporting the technical case study **Fisher Information and Parameter Uncertainty in Nonlinear Models: A Case Study in Forecasting a Company’s Growth**.

Using quarterly paid-subscriber counts from a publicly traded technology company (2020–2026) reported in SEC EDGAR filings, the project traces how parameter degeneracy arises in nonlinear least-squares regression, how dimensionless Fisher information spectra quantify practical identifiability, how local covariance matrices and joint confidence ellipses evolve as additional observations become available, and why out-of-sample forecast errors can exceed nominal prediction intervals under structural model mismatch.

---

## 🗺️ Visual Architecture & Scientific Figures

The project provides self-contained scripts generating all 12 scientific figures used in the article:

### 1. [Quarterly Paid-Subscriber Growth Dataset (2020–2021)](code/generate_subscriber_growth_data.py)
![Quarterly Subscriber Growth Dataset](images/subscriber_growth_2020_2021.png)
* **Empirical Baseline**: Plots the initial eight quarterly paid-subscriber counts from Q1 2020 (`1.1 million`) through Q4 2021 (`2.5 million`) used for the initial parameter estimation and uncertainty analysis.
* **Script**: `code/generate_subscriber_growth_data.py`

---

### 2. [Mathematical Properties of the Logistic Growth Model](code/generate_logistic_growth_model_properties.py)
![Mathematical Properties of the Logistic Growth Model](images/logistic_growth_model_properties.png)
* **Model Dynamics**: Visualizes the three-parameter logistic solution $N(t; K, r, t_0) = K / (1 + e^{-r(t - t_0)})$ alongside its derivative $\frac{dN}{dt} = rN(1 - N/K)$, highlighting saturation level $K$, half-saturation point $N(t_0) = K/2$, and peak growth rate $rK/4$.
* **Script**: `code/generate_logistic_growth_model_properties.py`

---

### 3. [Goodness of Fit of the Logistic Growth Model](code/generate_logistic_growth_model_goodness_of_fit.py)
![Goodness of Fit of the Logistic Growth Model](images/logistic_growth_model_goodness_of_fit.png)
* **Illusory Goodness of Fit**: Demonstrates simultaneous three-parameter nonlinear least-squares fitting on the initial eight observations ($R^2 = 0.9891$, $\mathrm{RMSE} = 0.0453\text{ million}$) alongside residuals, where numerical optimization terminates at an unphysical $K \approx 47.4\text{ billion}$ subscribers.
* **Script**: `code/generate_logistic_growth_model_goodness_of_fit.py`

---

### 4. [Similar Fits, Different Predictions](code/generate_logistic_growth_model_similar_fits_different_predictions.py)
![Similar Fits, Different Predictions](images/logistic_growth_model_similar_fits_different_predictions.png)
* **Forecast Divergence**: Compares constrained logistic fits at $K \in \{4, 10, 50\}\text{ million}$ (all achieving $R^2 > 0.98$ on 2020–2021) extrapolated through December 2025, yielding divergent projections of $3.9$, $7.3$, and $12.0\text{ million}$ subscribers.
* **Script**: `code/generate_logistic_growth_model_similar_fits_different_predictions.py`

---

### 5. [Model Sensitivity and Parameter Degeneracy](code/generate_model_sensitivity_parameter_degeneracy.py)
![Model Sensitivity and Parameter Degeneracy](images/model_sensitivity_parameter_degeneracy.png)
* **Jacobian Column Geometry**: Contrasts linearly independent sensitivity columns against nearly collinear sensitivity vectors in prediction space ($\delta\mathbf{N} \simeq J(\boldsymbol{\theta})\,\delta\boldsymbol{\theta}$), with a magnified inset illustrating near-cancellation of compensating parameter perturbations.
* **Script**: `code/generate_model_sensitivity_parameter_degeneracy.py`

---

### 6. [Geometry of Parameter Uncertainty and Correlations](code/generate_parameter_uncertainty_confidence_ellipses.py)
![Geometry of Parameter Uncertainty and Correlations](images/parameter_uncertainty_confidence_ellipses.png)
* **Joint Confidence Ellipses**: Illustrates nominal 68% and 95% confidence regions ($\chi^2_2$ thresholds) in unit-variance coordinates for correlation coefficients $\rho = 0$, $\rho = +0.9$, and $\rho = -0.9$ along with principal axes.
* **Script**: `code/generate_parameter_uncertainty_confidence_ellipses.py`

---

### 7. [Scaled Jacobian Matrix of the Logistic Growth Model](code/generate_logistic_growth_model_jacobian_matrix.py)
![Scaled Jacobian Matrix](images/logistic_growth_model_jacobian_matrix.png)
* **Numerical Sensitivity Structure**: Displays the $8 \times 3$ scaled Jacobian matrix $\widetilde{J}(\boldsymbol{\theta}_*) = J(\boldsymbol{\theta}_*) D$ at the reference saturation level $K_* = 10\text{ million}$, highlighting the near-antiparallel alignment ($\cos = -0.9987$) between saturation level $K$ and inflection time $t_0$.
* **Script**: `code/generate_logistic_growth_model_jacobian_matrix.py`

---

### 8. [Fisher Information and Parameter Sensitivity](code/generate_logistic_growth_model_fisher_information.py)
![Fisher Information and Parameter Sensitivity](images/logistic_growth_model_fisher_information.png)
* **Spectral Analysis**: Plots the three columns of $\widetilde{J}(\boldsymbol{\theta}_*)$, normalized eigenvalues of $\widetilde{\mathcal{I}} = \frac{1}{\sigma^2}\widetilde{J}^\top\widetilde{J}$ (spectral condition number $\kappa \approx 2.6 \times 10^5$), and components of the least-constrained eigenvector $\mathbf{v}_3 \approx (+0.51, -0.11, +0.85)^\top$.
* **Script**: `code/generate_logistic_growth_model_fisher_information.py`

---

### 9. [Evolution of Parameter Identifiability (8 to 24 Observations)](code/generate_extended_observations_figures.py)
![Evolution of Parameter Identifiability](images/extended_observations_parameter_identifiability.png)
* **Sequential Extension**: Tracks the transition from the boundary regime ($K \to \infty$ for $n = 8\dots 14$) to finite interior estimates starting at $n = 15$ ($46.8\text{ million}$, Q3 2023) through $n = 24$ ($19.7\text{ million}$, Q4 2025), alongside fixed-reference Fisher eigenvalues and condition numbers ($\kappa$ dropping from $2.6 \times 10^5$ to $6.4 \times 10^2$).
* **Script**: `code/generate_extended_observations_figures.py`

---

### 10. [Evolution of Parameter Confidence Regions](code/generate_extended_observations_figures.py)
![Evolution of Parameter Confidence Regions](images/extended_observations_pairwise_ellipses.png)
* **Contraction vs. Persistent Correlation**: Plots pairwise nominal 95% Fisher-based confidence ellipses across four observation periods (`n = 15, 18, 20, 24`) with magnified insets, showing shrinking marginal uncertainties alongside persistent parameter correlations and early unphysical boundary crossings ($K < 0$).
* **Script**: `code/generate_extended_observations_figures.py`

---

### 11. [Evolution of Forecasts and Predictive Uncertainty](code/generate_extended_observations_figures.py)
![Evolution of Forecasts and Predictive Uncertainty](images/extended_observations_forecast_evolution.png)
* **Delta-Method Propagation**: Evaluates historical forecasts for December 2025, horizon scaling of relative forecast standard errors ($\sigma_N^2(t) \simeq \nabla_{\boldsymbol{\theta}}N^\top C\,\nabla_{\boldsymbol{\theta}}N$), and long-term extrapolation through December 2030 with a nominal 95% pointwise confidence band.
* **Script**: `code/generate_extended_observations_figures.py`

---

### 12. [Comparison of Forecasts with 2026 Observations](code/generate_extended_observations_figures.py)
![Comparison with 2026 Observations](images/extended_observations_2026_comparison.png)
* **Out-of-Sample Stress Test**: Compares forecasts and nominal 95% prediction intervals from the 24-quarter fit against actual Q1–Q3 2026 subscriber counts (`12.5`, `12.7`, `13.1 million`), where all three observations fall below the lower prediction bounds.
* **Script**: `code/generate_extended_observations_figures.py`

---

## 📁 Directory Structure

```
fisher_information_parameter_uncertainty/
├── README.md                                                 # Project documentation, figure gallery & bibliography
├── requirements.txt                                          # Python dependencies
├── data/                                                     # Precomputed numerical summaries & Figure 4/8 table exports
│   ├── logistic_growth_model_fixed_saturation_fits.csv       # Constrained fits for K ∈ {4, 10, 50} million & 2025 projections
│   ├── logistic_growth_model_fisher_information.json         # Initial n = 8 Jacobian, Fisher matrix & eigen-decomposition
│   ├── logistic_growth_model_fisher_information_summary.csv  # Summary table of Fisher spectra & parameter sensitivities
│   └── logistic_growth_model_extended_observations.json      # Precomputed sequential results (n = 8…24) for Figures 9–12
├── images/                                                   # Pre-rendered publication figures (1–12) & article tables (1–3)
│   ├── subscriber_growth_2020_2021.png
│   ├── logistic_growth_model_properties.png
│   ├── logistic_growth_model_goodness_of_fit.png
│   ├── logistic_growth_model_similar_fits_different_predictions.png
│   ├── model_sensitivity_parameter_degeneracy.png
│   ├── parameter_uncertainty_confidence_ellipses.png
│   ├── logistic_growth_model_jacobian_matrix.png
│   ├── logistic_growth_model_fisher_information.png
│   ├── extended_observations_parameter_identifiability.png
│   ├── extended_observations_pairwise_ellipses.png
│   ├── extended_observations_forecast_evolution.png
│   ├── extended_observations_2026_comparison.png
│   ├── table_1.png
│   ├── table_2.png
│   └── table_3.png
├── code/                                                     # Standalone, runnable figure-generation scripts
│   ├── generate_all_figures.py                               # Master batch runner for all 12 scientific figures
│   ├── generate_subscriber_growth_data.py
│   ├── generate_logistic_growth_model_properties.py
│   ├── generate_logistic_growth_model_goodness_of_fit.py
│   ├── generate_logistic_growth_model_similar_fits_different_predictions.py
│   ├── generate_model_sensitivity_parameter_degeneracy.py
│   ├── generate_parameter_uncertainty_confidence_ellipses.py
│   ├── generate_logistic_growth_model_jacobian_matrix.py
│   ├── generate_logistic_growth_model_fisher_information.py
│   └── generate_extended_observations_figures.py             # Renders Figures 9–12 from precomputed JSON summaries
└── tests/                                                    # Automated mathematical, statistical & rendering validation suite
    ├── __init__.py
    └── test_models_and_figures.py                            # Logistic ODE, Fisher, covariance, forecast & figure integrity tests
```

---

## 💻 Installation & Dependencies

The codebase requires Python 3.10+ with standard scientific libraries:

```bash
# Navigate to the project directory
cd fisher_information_parameter_uncertainty

# Create and activate a clean virtual environment
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### Dependencies
* `numpy >= 1.24.0`: Vectorized computations, SVD spectra, and linear algebra
* `scipy >= 1.10.0`: Trust-region reflective nonlinear least squares, root finding, and probability quantiles
* `matplotlib >= 3.7.0`: Multi-panel publication figure rendering and zoomed insets
* `pillow >= 9.5.0`: PNG format and dimension verification
* `pytest >= 7.0.0`: Automated unit test execution

---

## 🚀 Usage

### Generate All 12 Scientific Figures
To re-render all 12 article figures into `images/`:

```bash
python3 code/generate_all_figures.py
```

### Run Scripts Individually
```bash
python3 code/generate_subscriber_growth_data.py
python3 code/generate_logistic_growth_model_properties.py
python3 code/generate_logistic_growth_model_goodness_of_fit.py
python3 code/generate_logistic_growth_model_similar_fits_different_predictions.py
python3 code/generate_model_sensitivity_parameter_degeneracy.py
python3 code/generate_parameter_uncertainty_confidence_ellipses.py
python3 code/generate_logistic_growth_model_jacobian_matrix.py
python3 code/generate_logistic_growth_model_fisher_information.py
python3 code/generate_extended_observations_figures.py
```

Figures are written to `images/` (Figures 9–12 read the precomputed summaries stored in `data/logistic_growth_model_extended_observations.json`).

---

## 🧪 Running the Test Suite

Run the unit and figure-generation test suite using either `unittest` or `pytest`:

```bash
# Using Python standard library unittest
python3 -m unittest discover -s tests -v

# Or using pytest
pytest tests/ -v
```

The test suite validates:
1. **Logistic ODE & Jacobians**: Agreement between `DOP853` ODE integration and closed-form solutions, inflection-point identities, central finite-difference checks on analytical Jacobians, and reciprocal-parameterization equivalence down to $q = 0$.
2. **Initial & Sequential Fits**: Exact reproduction of Table 1 constrained fits, unconstrained $n=8$ fit metrics ($K \approx 47.4\text{ billion}$, $\mathrm{RMSE} = 0.0453$, $R^2 = 0.9891$), scaled Jacobian cosine similarity (`−0.9987`), Fisher spectra, $n = 14 \to 15$ identifiability transition, and eigenvalue monotonicity.
3. **Scaling Invariance, Forecasts & 2026 Validation**: Exact invariance of $C = D\widetilde{\mathcal{I}}^{-1}D^\top$ under arbitrary diagonal scaling $D$, boundary crossings of the 95% confidence ellipses at $n = 15$, Table 2 delta-method confidence intervals, and Table 3 2026 out-of-sample prediction intervals.
4. **Isolated Asset & Figure Integrity**: Presence/integrity of all 12 article figures plus `table_1.png`, `table_2.png`, and `table_3.png`, alongside standalone temporary-directory rendering of all 12 figures.

---

## 📚 References & Further Reading

1. **Malthus, T. R. (1798).** *An Essay on the Principle of Population, as It Affects the Future Improvement of Society, with Remarks on the Speculations of Mr. Godwin, M. Condorcet, and Other Writers.* London: J. Johnson, 1st ed. [Original text: Project Gutenberg](https://www.gutenberg.org/files/4239/4239-h/4239-h.htm)
2. **Verhulst, P.-F. (1838).** *Notice sur la loi que la population suit dans son accroissement.* Correspondance Mathématique et Physique, 10, 113–121. [Original text (PDF)](https://userpages.umbc.edu/~rostamia/math481/1838-Verhulst.pdf)
3. **Pearl, R., & Reed, L. J. (1920).** *On the Rate of Growth of the Population of the United States since 1790 and Its Mathematical Representation.* Proceedings of the National Academy of Sciences, 6(6), 275–288. [DOI: 10.1073/pnas.6.6.275](https://doi.org/10.1073/pnas.6.6.275)
4. **Fisher, R. A. (1925).** *Theory of Statistical Estimation.* Proceedings of the Cambridge Philosophical Society, 22(5), 700–725. [DOI: 10.1017/S0305004100009580](https://doi.org/10.1017/S0305004100009580) · [Original paper (University of Adelaide)](https://hdl.handle.net/2440/15186)
5. **Rao, C. R. (1945).** *Information and the Accuracy Attainable in the Estimation of Statistical Parameters.* Bulletin of the Calcutta Mathematical Society, 37, 81–91. [Reprint DOI: 10.1007/978-1-4612-0919-5_16](https://doi.org/10.1007/978-1-4612-0919-5_16)
6. **Cramér, H. (1946).** *Mathematical Methods of Statistics.* Princeton University Press. [DOI: 10.1515/9781400883868](https://doi.org/10.1515/9781400883868)
7. **Griliches, Z. (1957).** *Hybrid Corn: An Exploration in the Economics of Technological Change.* Econometrica, 25(4), 501–522. [DOI: 10.2307/1905380](https://doi.org/10.2307/1905380)
8. **Bellman, R., & Åström, K. J. (1970).** *On Structural Identifiability.* Mathematical Biosciences, 7(3–4), 329–339. [DOI: 10.1016/0025-5564(70)90132-X](https://doi.org/10.1016/0025-5564%2870%2990132-X) · [Lund University publication record](https://lup.lub.lu.se/record/8867202)
9. **Bates, D. M., & Watts, D. G. (1988).** *Nonlinear Regression Analysis and Its Applications.* John Wiley & Sons. [DOI: 10.1002/9780470316757](https://doi.org/10.1002/9780470316757)
10. **Casella, G., & Berger, R. L. (2002).** *Statistical Inference.* 2nd ed., Duxbury. [Publisher's page](https://www.cengage.com/c/statistical-inference-2e-casella-berger/9780534243128)
11. **Raue, A., Kreutz, C., Maiwald, T., Bachmann, J., Schilling, M., Klingmüller, U., & Timmer, J. (2009).** *Structural and Practical Identifiability Analysis of Partially Observed Dynamical Models by Exploiting the Profile Likelihood.* Bioinformatics, 25(15), 1923–1929. [DOI: 10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358)
12. **Duolingo, Inc. (2021).** *Registration Statement on Form S-1.* U.S. Securities and Exchange Commission (SEC), June 28, 2021. [Original SEC filing](https://www.sec.gov/Archives/edgar/data/1562088/000162828021013065/duolingos-1.htm)
13. **Duolingo, Inc. (2022).** *Fourth Quarter and Full Year 2021 Results.* Form 8-K, U.S. Securities and Exchange Commission (SEC), March 3, 2022. [Earnings release: SEC filing](https://www.sec.gov/Archives/edgar/data/1562088/000156208822000033/q4fy21pressrelease.htm) · [Shareholder letter: SEC filing](https://www.sec.gov/Archives/edgar/data/1562088/000156208822000033/duolingo_q4-2021xshareho.htm)
14. **Duolingo, Inc. (reporting periods 2021–2025).** *Quarterly Results and Shareholder Letters.* Investor Relations and U.S. Securities and Exchange Commission (SEC) filings. [Quarterly results archive](https://investors.duolingo.com/financials) · [Q4 2025 shareholder letter: SEC filing](https://www.sec.gov/Archives/edgar/data/1562088/000162828026012246/q4fy25duolingo12-31x25shar.htm)
15. **Duolingo, Inc. (2026).** *Quarterly Reports on Form 10-Q for the First Three Quarters of 2026.* U.S. Securities and Exchange Commission (SEC). [Q1 2026](https://www.sec.gov/Archives/edgar/data/1562088/000162828026029976/duol-20260331.htm) · [Q2 2026](https://www.sec.gov/Archives/edgar/data/1562088/000162828026053603/duol-20260630.htm) · [Q3 2026](https://www.sec.gov/Archives/edgar/data/1562088/000162828026069692/duol-20260930.htm)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

