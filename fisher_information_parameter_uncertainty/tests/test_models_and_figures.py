#!/usr/bin/env python3
"""
Unit test suite for:
"Fisher information and parameter uncertainty in nonlinear models"
Compatible with both unittest and pytest:
    python3 -m unittest discover -s tests -v
    pytest tests/ -v
"""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from PIL import Image
from scipy.integrate import solve_ivp

TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
CODE_DIR = PROJECT_DIR / "code"
DATA_DIR = PROJECT_DIR / "data"
IMAGES_DIR = PROJECT_DIR / "images"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def _load_code_module(module_name: str) -> Any:
    """Import a figure-generation module from CODE_DIR without relying on IDE extraPaths."""
    return importlib.import_module(module_name)


fig1_data = _load_code_module("generate_subscriber_growth_data")
fig2_props = _load_code_module("generate_logistic_growth_model_properties")
fig3_gof = _load_code_module("generate_logistic_growth_model_goodness_of_fit")
fig4_sim = _load_code_module("generate_logistic_growth_model_similar_fits_different_predictions")
fig5_deg = _load_code_module("generate_model_sensitivity_parameter_degeneracy")
fig6_ell = _load_code_module("generate_parameter_uncertainty_confidence_ellipses")
fig7_jac = _load_code_module("generate_logistic_growth_model_jacobian_matrix")
fig8_fish = _load_code_module("generate_logistic_growth_model_fisher_information")
ext_figs = _load_code_module("generate_extended_observations_figures")


class contextlib_exitstack:
    """Apply a list of (module, attr, value) mock.patch.object contexts."""

    def __init__(self, specs):
        self._patches = [mock.patch.object(mod, attr, val) for mod, attr, val in specs]

    def __enter__(self):
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for p in reversed(self._patches):
            p.stop()
        return False


class TestLogisticGrowthMathematics(unittest.TestCase):
    """Test exact ODE integration, inflection properties, Jacobians, and dual parameterizations."""

    def test_ode_solution_and_inflection_properties(self):
        K, r, t0 = 19.68, 0.1499, 19.60
        N0 = float(fig8_fish.logistic_model(0.0, K, r, t0))

        sol = solve_ivp(
            lambda _t, y: [r * y[0] * (1.0 - y[0] / K)],
            (0.0, 40.0),
            [N0],
            t_eval=np.linspace(0.0, 40.0, 81),
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
        )
        self.assertTrue(sol.success)
        exact = fig8_fish.logistic_model(sol.t, K, r, t0)
        np.testing.assert_allclose(sol.y[0], exact, rtol=1e-9, atol=1e-11)

        # Inflection point identities: N(t0) = K/2 and dN/dt|_{t0} = r*K/4
        self.assertAlmostEqual(float(fig8_fish.logistic_model(t0, K, r, t0)), 0.5 * K, places=12)
        eps = 1e-6
        slope_t0 = (fig8_fish.logistic_model(t0 + eps, K, r, t0) - fig8_fish.logistic_model(t0 - eps, K, r, t0)) / (2.0 * eps)
        self.assertAlmostEqual(float(slope_t0), 0.25 * r * K, places=9)

    def test_analytical_jacobian_vs_finite_differences_and_signs(self):
        t = np.linspace(0.0, 30.0, 31)
        K, r, t0 = 10.0, 0.13253264, 15.491966
        J = ext_figs.jacobian_theta(t, K, r, t0)

        params = np.array([K, r, t0], dtype=float)
        J_fd = np.zeros((len(t), 3), dtype=float)
        eps = 1e-7
        for j in range(3):
            h = eps * max(1.0, abs(params[j]))
            p_plus = params.copy()
            p_minus = params.copy()
            p_plus[j] += h
            p_minus[j] -= h
            J_fd[:, j] = (ext_figs.logistic_theta(t, *p_plus) - ext_figs.logistic_theta(t, *p_minus)) / (2.0 * h)

        np.testing.assert_allclose(J, J_fd, rtol=1e-7, atol=1e-9)

        self.assertTrue(np.all(J[:, 0] > 0.0))
        self.assertTrue(np.all(J[:, 2] < 0.0))
        self.assertTrue(np.all(J[t < t0, 1] < 0.0))
        self.assertTrue(np.all(J[t > t0, 1] > 0.0))

    def test_reciprocal_parameterization_and_exponential_limit(self):
        t = np.arange(24, dtype=float)
        K, r, t0 = 24.627862, 0.13979824, 22.300917
        q = 1.0 / K
        N0 = float(ext_figs.logistic_theta(np.array([0.0]), K, r, t0)[0])

        y_theta = ext_figs.logistic_theta(t, K, r, t0)
        y_psi = N0 * np.exp(r * t) / (1.0 + q * N0 * (np.exp(r * t) - 1.0))
        np.testing.assert_allclose(y_theta, y_psi, rtol=1e-12, atol=1e-12)

        y_exp = N0 * np.exp(r * t) / (1.0 + 0.0 * N0 * (np.exp(r * t) - 1.0))
        np.testing.assert_allclose(y_exp, N0 * np.exp(r * t), rtol=1e-13)


class TestInitialDatasetFitsAndFisherAnalysis(unittest.TestCase):
    """Test initial n = 8 (2020-2021) fits, scaled Jacobian, and Fisher spectral diagnostics."""

    def test_fixed_saturation_table1_fits_and_2025_forecasts(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            with mock.patch.object(fig4_sim, "OUTPUT_CSV", Path(tmp_str) / "fixed_k.csv"):
                rows = fig4_sim.run_fixed_saturation_fits()

        by_k = {int(row["k_fixed"]): row for row in rows}
        self.assertAlmostEqual(by_k[4]["r_hat"], 0.1958, places=4)
        self.assertAlmostEqual(by_k[4]["t0_hat"], 4.92, places=2)
        self.assertAlmostEqual(by_k[4]["rmse"], 0.0598, places=4)
        self.assertAlmostEqual(by_k[4]["r2"], 0.9809, places=4)
        self.assertAlmostEqual(by_k[4]["prediction_2025_q4"], 3.9, places=1)

        self.assertAlmostEqual(by_k[10]["r_hat"], 0.1325, places=4)
        self.assertAlmostEqual(by_k[10]["t0_hat"], 15.49, places=2)
        self.assertAlmostEqual(by_k[10]["rmse"], 0.0472, places=4)
        self.assertAlmostEqual(by_k[10]["r2"], 0.9881, places=4)
        self.assertAlmostEqual(by_k[10]["prediction_2025_q4"], 7.3, places=1)

        self.assertAlmostEqual(by_k[50]["r_hat"], 0.1129, places=4)
        self.assertAlmostEqual(by_k[50]["t0_hat"], 33.22, places=2)
        self.assertAlmostEqual(by_k[50]["rmse"], 0.0455, places=4)
        self.assertAlmostEqual(by_k[50]["r2"], 0.9890, places=4)
        self.assertAlmostEqual(by_k[50]["prediction_2025_q4"], 12.0, places=1)

    def test_unconstrained_fit_ssr_and_goodness_of_fit(self):
        K_hat, _r_hat, _t0_hat, _y_hat, _e_obs, ssr, rmse, r2 = fig3_gof.fit_logistic_direct()
        self.assertAlmostEqual(K_hat / 1000.0, 47.4, places=1)
        self.assertAlmostEqual(rmse, 0.0453, places=4)
        self.assertAlmostEqual(r2, 0.9891, places=4)
        self.assertGreater(ssr, 0.0)

    def test_reference_scaled_jacobian_and_fisher_spectrum(self):
        J_tilde, cos_K_t0, (_k_star, r_star, t0_star) = fig7_jac.compute_reference_scaled_jacobian()
        self.assertEqual(J_tilde.shape, (8, 3))
        self.assertAlmostEqual(cos_K_t0, -0.9987, places=4)
        np.testing.assert_allclose(np.round(J_tilde[0], 3), [1.137, -2.070, -0.935])
        np.testing.assert_allclose(np.round(J_tilde[-1], 3), [2.450, -2.082, -1.716])

        diag10 = fig8_fish.evaluate_fisher_diagnostics("K10", 10.0, r_star, t0_star)
        lam_norm = diag10["normalized_eigenvalues"]
        v3 = diag10["v3_weakest_direction"]
        self.assertAlmostEqual(lam_norm[0], 1.0, places=12)
        self.assertAlmostEqual(lam_norm[1], 1.31e-2, places=4)
        self.assertAlmostEqual(lam_norm[2], 3.79e-6, places=8)
        np.testing.assert_allclose(np.round(v3, 2), [0.51, -0.11, 0.85])
        self.assertAlmostEqual(diag10["condition_number"] / 1e5, 2.64, places=2)


class TestExtendedObservationsUncertaintyAndForecasts(unittest.TestCase):
    """Test scaling invariance, sequential identifiability, ellipses, and 2026 forecasts."""

    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads((DATA_DIR / "logistic_growth_model_extended_observations.json").read_text(encoding="utf-8"))
        cls.exps_by_n = {e["n_obs"]: e for e in cls.payload["experiments"]}

    def test_covariance_and_correlation_invariance_under_parameter_scaling(self):
        t = np.arange(24, dtype=float)
        bp = self.exps_by_n[24]["best_parameters"]
        sigma2 = self.exps_by_n[24]["goodness_of_fit_logistic"]["sigma2"]
        J = ext_figs.jacobian_theta(t, bp["K"], bp["r"], bp["t0"])

        def cov_and_cond(D_diag):
            D = np.diag(D_diag)
            _u, sv, vt = np.linalg.svd((J @ D) / np.sqrt(sigma2), full_matrices=False)
            eigvals = sv ** 2
            C_tilde = (vt.T * (1.0 / eigvals)) @ vt
            return D @ C_tilde @ D.T, float(eigvals[0] / eigvals[-1])

        cov_a, cond_a = cov_and_cond([1.0, 1.0, 1.0])
        cov_b, cond_b = cov_and_cond([bp["K"], bp["r"], 7.0])
        cov_c, _cond_c = cov_and_cond([100.0, 0.05, 23.0])

        self.assertNotAlmostEqual(cond_a, cond_b)
        np.testing.assert_allclose(cov_a, cov_b, rtol=1e-12)
        np.testing.assert_allclose(cov_b, cov_c, rtol=1e-12)

    def test_identifiability_transition_eigenvalue_monotonicity_and_correlations(self):
        for n in range(8, 15):
            self.assertEqual(self.exps_by_n[n]["fit_status"], "exponential_boundary")
        for n in range(15, 25):
            self.assertEqual(self.exps_by_n[n]["fit_status"], "finite_optimum")

        lam_seq = np.array([self.exps_by_n[n]["fisher_fixed_reference"]["eigenvalues"] for n in range(8, 25)])
        self.assertTrue(np.all(np.diff(lam_seq, axis=0) >= -1e-10))
        self.assertAlmostEqual(self.exps_by_n[8]["fisher_fixed_reference"]["condition_number"] / 1e5, 2.64, places=2)
        self.assertAlmostEqual(self.exps_by_n[24]["fisher_fixed_reference"]["condition_number"] / 1e2, 6.43, places=2)

        self.assertAlmostEqual(self.exps_by_n[15]["best_parameters"]["K"], 46.8, places=1)
        self.assertAlmostEqual(self.exps_by_n[18]["best_parameters"]["K"], 37.5, places=1)
        self.assertAlmostEqual(self.exps_by_n[20]["best_parameters"]["K"], 24.6, places=1)
        self.assertAlmostEqual(self.exps_by_n[24]["best_parameters"]["K"], 19.7, places=1)

        unc15 = self.exps_by_n[15]["uncertainty_and_linearization"]
        unc20 = self.exps_by_n[20]["uncertainty_and_linearization"]
        unc24 = self.exps_by_n[24]["uncertainty_and_linearization"]

        self.assertAlmostEqual(100.0 * unc15["u_K"], 86.0, places=0)
        self.assertAlmostEqual(100.0 * unc20["u_K"], 11.3, places=1)
        self.assertAlmostEqual(100.0 * unc24["u_K"], 3.7, places=1)
        self.assertAlmostEqual(100.0 * unc15["u_r"], 6.9, places=1)
        self.assertAlmostEqual(100.0 * unc24["u_r"], 2.2, places=1)
        self.assertAlmostEqual(unc15["std_t0"], 8.6, places=1)
        self.assertAlmostEqual(unc24["std_t0"], 0.5, places=1)

        self.assertTrue(unc15["ellipses_orig"]["K_r"]["level_95"]["crosses_bound_0"])
        self.assertFalse(self.exps_by_n[18]["uncertainty_and_linearization"]["ellipses_orig"]["K_r"]["level_95"]["crosses_bound_0"])

        self.assertAlmostEqual(unc24["rho_K_t0"], 0.995, places=3)
        self.assertAlmostEqual(unc24["rho_K_r"], -0.929, places=3)
        self.assertAlmostEqual(unc24["rho_r_t0"], -0.945, places=3)

    def test_table2_forecasts_and_table3_2026_out_of_sample_validation(self):
        fc24 = self.exps_by_n[24]["forecasts"]["fixed_calendar"]
        q4_26 = fc24["Q4 2026"]
        q4_27 = self.exps_by_n[24]["forecasts"]["relative_horizons"]["h_8"]
        q4_30 = fc24["Q4 2030"]

        self.assertAlmostEqual(q4_26["forecast_mean"], 14.80, places=2)
        self.assertAlmostEqual(q4_26["forecast_std_mean"], 0.19, places=2)
        self.assertAlmostEqual(q4_26["lower_95_mean"], 14.42, places=2)
        self.assertAlmostEqual(q4_26["upper_95_mean"], 15.17, places=2)

        self.assertAlmostEqual(q4_27["forecast_mean"], 16.66, places=2)
        self.assertAlmostEqual(q4_27["forecast_std_mean"], 0.33, places=2)
        self.assertAlmostEqual(q4_27["lower_95_mean"], 16.01, places=2)
        self.assertAlmostEqual(q4_27["upper_95_mean"], 17.31, places=2)

        self.assertAlmostEqual(q4_30["forecast_mean"], 19.11, places=2)
        self.assertAlmostEqual(q4_30["forecast_std_mean"], 0.62, places=2)
        self.assertAlmostEqual(q4_30["lower_95_mean"], 17.90, places=2)
        self.assertAlmostEqual(q4_30["upper_95_mean"], 20.32, places=2)

        bp = self.exps_by_n[24]["best_parameters"]
        sigma2 = self.exps_by_n[24]["goodness_of_fit_logistic"]["sigma2"]
        C_orig = np.array(self.exps_by_n[24]["uncertainty_and_linearization"]["covariance_matrix"])

        t_2026 = np.array([24.0, 25.0, 26.0])
        actual_2026 = [12.5, 12.7, 13.1]
        expected_rows = [
            (12.97, 3.8, 12.69, 13.26),
            (13.62, 7.2, 13.29, 13.94),
            (14.23, 8.6, 13.85, 14.60),
        ]
        preds = ext_figs.logistic_theta(t_2026, bp["K"], bp["r"], bp["t0"])
        J_26 = ext_figs.jacobian_theta(t_2026, bp["K"], bp["r"], bp["t0"])

        for idx, (y_act, (exp_pred, exp_pct, exp_lo, exp_hi)) in enumerate(zip(actual_2026, expected_rows)):
            g = J_26[idx]
            var_mean = float(g @ C_orig @ g)
            se_pred = float(np.sqrt(var_mean + sigma2))
            lo_95 = float(preds[idx] - ext_figs.Z_95 * se_pred)
            hi_95 = float(preds[idx] + ext_figs.Z_95 * se_pred)
            pct_over = float(100.0 * (preds[idx] - y_act) / y_act)

            self.assertAlmostEqual(float(preds[idx]), exp_pred, places=2)
            self.assertAlmostEqual(pct_over, exp_pct, places=1)
            self.assertAlmostEqual(lo_95, exp_lo, places=2)
            self.assertAlmostEqual(hi_95, exp_hi, places=2)
            self.assertLess(y_act, lo_95)


class TestIsolatedFigureGeneration(unittest.TestCase):
    """Test committed PNG integrity and isolated regeneration of all 12 article figures."""

    ARTICLE_IMAGES = [
        "subscriber_growth_2020_2021.png",
        "logistic_growth_model_properties.png",
        "logistic_growth_model_goodness_of_fit.png",
        "logistic_growth_model_similar_fits_different_predictions.png",
        "model_sensitivity_parameter_degeneracy.png",
        "parameter_uncertainty_confidence_ellipses.png",
        "logistic_growth_model_jacobian_matrix.png",
        "logistic_growth_model_fisher_information.png",
        "extended_observations_parameter_identifiability.png",
        "extended_observations_pairwise_ellipses.png",
        "extended_observations_forecast_evolution.png",
        "extended_observations_2026_comparison.png",
    ]

    TABLE_IMAGES = [
        "table_1.png",
        "table_2.png",
        "table_3.png",
    ]

    def _verify_png(self, path: Path, min_w: int = 1800, min_h: int = 1000):
        self.assertTrue(path.exists(), f"Expected PNG not found: {path}")
        self.assertGreater(path.stat().st_size, 40 * 1024)
        with open(path, "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
        with Image.open(path) as img:
            self.assertEqual(img.format, "PNG")
            w, h = img.size
            self.assertGreaterEqual(w, min_w)
            self.assertGreaterEqual(h, min_h)

    def test_committed_images_match_exact_article_set(self):
        actual = sorted(p.name for p in IMAGES_DIR.glob("*.png"))
        self.assertEqual(actual, sorted(self.ARTICLE_IMAGES + self.TABLE_IMAGES))
        for fname in self.ARTICLE_IMAGES:
            self._verify_png(IMAGES_DIR / fname)
        for fname in self.TABLE_IMAGES:
            self._verify_png(IMAGES_DIR / fname, min_w=1000, min_h=300)

    def test_generate_all_figures_isolated(self):
        payload = json.loads((DATA_DIR / "logistic_growth_model_extended_observations.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)

            standalone_specs = [
                ("fig1.png", fig1_data.create_figure, []),
                ("fig2.png", fig2_props.create_figure, []),
                ("fig3.png", fig3_gof.create_figure, []),
                ("fig4.png", fig4_sim.create_figure, [(fig4_sim, "OUTPUT_CSV", tmp / "f4.csv")]),
                ("fig5.png", fig5_deg.create_figure, []),
                ("fig6.png", fig6_ell.create_figure, []),
                ("fig7.png", fig7_jac.create_figure, []),
                (
                    "fig8.png",
                    fig8_fish.create_figure,
                    [
                        (fig8_fish, "OUTPUT_JSON", tmp / "f8.json"),
                        (fig8_fish, "OUTPUT_CSV", tmp / "f8.csv"),
                    ],
                ),
            ]
            for fname, fn, patches_list in standalone_specs:
                out_p = tmp / fname
                with contextlib_exitstack(patches_list):
                    fn(out_p)
                self._verify_png(out_p)

            p9, p10, p11, p12 = tmp / "fig9.png", tmp / "fig10.png", tmp / "fig11.png", tmp / "fig12.png"
            with (
                mock.patch.object(ext_figs, "FIG_PUB_9_PATH", p9),
                mock.patch.object(ext_figs, "FIG_PUB_11_PATH", p11),
                mock.patch.object(ext_figs, "FIG_PUB_12_PATH", p12),
            ):
                ext_figs.plot_figure_9_parameter_identifiability(payload)
                ext_figs.plot_figure_10_pairwise_ellipses(payload, p10)
                ext_figs.plot_figure_11_forecast_evolution(payload)
                ext_figs.plot_figure_12_2026_comparison(payload)

            for p in (p9, p10, p11, p12):
                self._verify_png(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)

