#!/usr/bin/env python3
"""Unit tests for 1D longitudinal velocity profiles and 2D streamfunction flows (Tasks 1.3 & 1.6)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.integrate import quad

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing import (  # noqa: E402
    GeneralizedLongitudinalFlow,
    MultiVortexFlow,
    ParabolicLongitudinalFlow,
    SingleVortexFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
    VortexSpec,
)


class TestFlowFields(unittest.TestCase):
    """Validate analytical derivatives, normalization, incompressibility, and bank impermeability."""

    def test_parabolic_profile_properties(self) -> None:
        L = 80.0
        U = 1.0
        flow = ParabolicLongitudinalFlow(river_width=L, mean_speed=U)
        self.assertAlmostEqual(flow.velocity(0.0), 0.0, places=14)
        self.assertAlmostEqual(flow.velocity(L), 0.0, places=14)
        self.assertAlmostEqual(flow.velocity(0.5 * L), 1.5 * U, places=14)
        self.assertAlmostEqual(flow.mean_velocity(), U, places=14)
        self.assertAlmostEqual(flow.max_velocity(), 1.5 * U, places=14)
        self.assertAlmostEqual(flow.min_velocity(), 0.0, places=14)

        mean_num, _ = quad(flow.velocity, 0.0, L, epsabs=1e-12, epsrel=1e-12)
        self.assertAlmostEqual(mean_num / L, U, places=11)

        # Finite-difference check on du/dy
        eps = 1e-6
        for y in (5.0, 23.0, 40.0, 67.0):
            fd = (flow.velocity(y + eps) - flow.velocity(y - eps)) / (2.0 * eps)
            self.assertAlmostEqual(flow.derivative(y), fd, places=9)

    def test_generalized_profile_normalization_and_parabolic_reduction(self) -> None:
        L = 80.0
        U = 1.2
        parab = ParabolicLongitudinalFlow(L, U)
        gen_p1 = GeneralizedLongitudinalFlow(L, U, exponent=1.0)

        ys = np.linspace(0.0, L, 201)
        np.testing.assert_allclose(gen_p1.velocity(ys), parab.velocity(ys), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(gen_p1.derivative(ys), parab.derivative(ys), rtol=1e-13, atol=1e-13)

        for p in (0.25, 0.40, 0.75, 1.50):
            with self.subTest(p=p):
                gen = GeneralizedLongitudinalFlow(L, U, exponent=p)
                self.assertAlmostEqual(gen.velocity(0.0), 0.0, places=14)
                self.assertAlmostEqual(gen.velocity(L), 0.0, places=14)
                mean_num, _ = quad(gen.velocity, 0.0, L, epsabs=1e-11, epsrel=1e-11)
                self.assertAlmostEqual(mean_num / L, U, places=9)

                # Interior derivative check
                eps = 1e-6
                for y in (12.0, 31.0, 55.0):
                    fd = (gen.velocity(y + eps) - gen.velocity(y - eps)) / (2.0 * eps)
                    self.assertAlmostEqual(gen.derivative(y), fd, places=8)

        # Consistently regularized generalized profile (Section 4.3, reg_eps > 0):
        # exact bank zeros, exact mean U, finite bank slopes, and exact derivative everywhere
        for reg_eps in (1e-3, 1e-2):
            with self.subTest(reg_eps=reg_eps):
                gen_reg = GeneralizedLongitudinalFlow(L, U, exponent=0.40, reg_eps=reg_eps)
                self.assertAlmostEqual(gen_reg.velocity(0.0), 0.0, places=14)
                self.assertAlmostEqual(gen_reg.velocity(L), 0.0, places=14)
                self.assertAlmostEqual(gen_reg.max_velocity(), gen_reg.velocity(0.5 * L), places=14)
                self.assertTrue(np.isfinite(gen_reg.derivative(0.0)))
                self.assertTrue(np.isfinite(gen_reg.derivative(L)))

                mean_reg, _ = quad(gen_reg.velocity, 0.0, L, epsabs=1e-12, epsrel=1e-12)
                self.assertAlmostEqual(mean_reg / L, U, places=11)

                h = 1e-4
                for y in (0.02, 1.5, 19.0, 40.0, 79.98):
                    fd4 = (
                        -gen_reg.velocity(y + 2.0 * h)
                        + 8.0 * gen_reg.velocity(y + h)
                        - 8.0 * gen_reg.velocity(y - h)
                        + gen_reg.velocity(y - 2.0 * h)
                    ) / (12.0 * h)
                    self.assertAlmostEqual(gen_reg.derivative(y), fd4, places=9)

    def test_single_and_multi_vortex_incompressibility_and_banks(self) -> None:
        vortex_flow = SingleVortexFlow(
            beta=0.5, amplitude=0.08, x_center=0.05, y_center=0.45, length_scale=0.15
        )
        multi_flow = MultiVortexFlow(
            beta=0.6,
            vortices=(
                VortexSpec(amplitude=0.06, x_center=-0.2, y_center=0.35, length_scale=0.14),
                VortexSpec(amplitude=-0.05, x_center=0.2, y_center=0.65, length_scale=0.16),
            ),
            background="parabolic",
        )

        test_points = [
            (-0.4, 0.15),
            (-0.1, 0.50),
            (0.0, 0.30),
            (0.18, 0.72),
            (0.35, 0.88),
        ]
        eps = 1e-7
        for flow in (vortex_flow, multi_flow):
            # Bank impermeability w_y(X, 0) = w_y(X, 1) = 0
            for X in np.linspace(-1.0, 1.0, 21):
                w_bot = flow.velocity(float(X), 0.0)
                w_top = flow.velocity(float(X), 1.0)
                self.assertAlmostEqual(float(w_bot[1]), 0.0, places=15)
                self.assertAlmostEqual(float(w_top[1]), 0.0, places=15)
                # Parabolic background + sin^2(pi Y) vortex also has w_x = 0 on banks
                self.assertAlmostEqual(float(w_bot[0]), 0.0, places=15)
                self.assertAlmostEqual(float(w_top[0]), 0.0, places=15)

            # Incompressibility tr(J_w) = 0 and Jacobian accuracy vs finite differences
            for X, Y in test_points:
                J = flow.jacobian(X, Y)
                self.assertAlmostEqual(float(np.trace(J)), 0.0, places=15)

                dwx_dX = (flow.velocity(X + eps, Y)[0] - flow.velocity(X - eps, Y)[0]) / (2.0 * eps)
                dwx_dY = (flow.velocity(X, Y + eps)[0] - flow.velocity(X, Y - eps)[0]) / (2.0 * eps)
                dwy_dX = (flow.velocity(X + eps, Y)[1] - flow.velocity(X - eps, Y)[1]) / (2.0 * eps)
                dwy_dY = (flow.velocity(X, Y + eps)[1] - flow.velocity(X, Y - eps)[1]) / (2.0 * eps)
                J_fd = np.array([[dwx_dX, dwx_dY], [dwy_dX, dwy_dY]])
                np.testing.assert_allclose(J, J_fd, rtol=1e-7, atol=1e-8)

    def test_zero_vortex_recovers_background(self) -> None:
        L = 80.0
        V = 1.5
        beta = 0.5
        parab = ParabolicLongitudinalFlow(L, beta * V).dimensionless(V)
        zero_vortex = SingleVortexFlow(beta=beta, amplitude=0.0, background="parabolic")

        for X in (-0.3, 0.0, 0.4):
            for Y in (0.0, 0.2, 0.5, 0.85, 1.0):
                w = zero_vortex.velocity(X, Y)
                J = zero_vortex.jacobian(X, Y)
                self.assertAlmostEqual(float(w[0]), float(parab.velocity(Y)), places=14)
                self.assertAlmostEqual(float(w[1]), 0.0, places=14)
                self.assertAlmostEqual(float(J[0, 1]), float(parab.derivative(Y)), places=14)

        # Also check StillWaterFlow and UniformLongitudinalFlow basic invariants
        still = StillWaterFlow(L)
        unif = UniformLongitudinalFlow(L, 0.75)
        self.assertEqual(still.max_velocity(), 0.0)
        self.assertEqual(unif.mean_velocity(), 0.75)


if __name__ == "__main__":
    unittest.main()

