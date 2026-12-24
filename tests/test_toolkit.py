"""Unit tests verifying core mathematical, geometric, neural, and verification contracts."""

import unittest
import numpy as np
import torch

from normalform_toolkit import (
    ContractingInternal,
    FeedbackLinearizableOscillator,
    InvertibleCouplingChart,
    NormalFormAE,
    QuadrupleTank,
    RidgeDynamics,
    StructuredNormalFormNet,
    Trajectory,
    check_chart,
    check_involutivity,
    chronological_split,
    conjugate_metric,
    fit_scale,
    obstruction_svd_diagnostic,
    paired_bootstrap,
    quadratic_local_bound,
    residual_tube,
    rollout,
    sampled_structure_diagnostics,
    solve_discrete_lyapunov,
    tank_zero_dynamics_potential,
)


class ToolkitContractTests(unittest.TestCase):
    def test_trajectory_contract_and_embargo(self):
        t = Trajectory(np.arange(41.0).reshape(-1, 1), np.ones((40, 1)), 0.1)
        a, b, c = chronological_split(t, 10, 13, 25, 28)
        self.assertEqual((a.n_steps, b.n_steps, c.n_steps), (10, 12, 12))
        self.assertEqual(a.x[-1, 0], 10.0)
        self.assertEqual(b.x[0, 0], 13.0)
        self.assertEqual(c.x[0, 0], 28.0)
        with self.assertRaises(ValueError):
            Trajectory(np.zeros((3, 2)), np.zeros((3, 1)), 1.0)

    def test_tank_geometry_and_zero_dynamics_lyapunov(self):
        plant = QuadrupleTank()
        u_star = np.array([3.0, 3.0])
        x_star = plant.equilibrium(u_star)
        self.assertLess(np.linalg.norm(plant.rhs(x_star, u_star)), 1e-12)
        report = check_chart(plant.chart(), plant.gain(), x_star)
        self.assertLess(report["input_annihilation_error"], 1e-12)
        self.assertLess(report["max_reconstruction_error"], 1e-12)
        self.assertAlmostEqual(report["det_jacobian"], 1.0, places=12)

        lyap = tank_zero_dynamics_potential(plant, x_star[2:] + np.array([0.4, -0.3]), x_star[:2])
        self.assertGreater(lyap["V"], 0.0)
        self.assertLess(lyap["V_dot"], 0.0)
        self.assertTrue(lyap["inside_positive_sublevel"])

    def test_frobenius_involutivity_positive_and_negative(self):
        # Negative witness: g1 = (1, 0, x2), g2 = (0, 1, 0) => [g1, g2] = (0, 0, -1) outside span
        g1 = lambda x: np.array([1.0, 0.0, x[1]])
        g2 = lambda x: np.array([0.0, 1.0, 0.0])
        neg = check_involutivity([g1, g2], np.array([0.2, 0.0, 0.1]))
        self.assertFalse(neg["involutive_at_x"])

        # Positive witness: constant quadruple-tank input columns commute identically
        plant = QuadrupleTank()
        g = plant.gain()
        pos = check_involutivity([lambda _x: g[:, 0], lambda _x: g[:, 1]], plant.equilibrium([3.0, 3.0]))
        self.assertTrue(pos["involutive_at_x"])

    def test_affine_obstruction_rank_tail_exceeds_six(self):
        plant = QuadrupleTank()
        x_star = plant.equilibrium([3.0, 3.0])
        e_star = plant.chart().encode(x_star)[:2]
        # Need >= 7 distinct e1 points (and varying xi1, xi2) to numerically witness rank > 6
        e_grid = np.array(
            [
                [e_star[0] + de1, e_star[1] + de2]
                for de1 in np.linspace(-1.2, 2.5, 10)
                for de2 in np.linspace(-1.2, 2.5, 10)
            ]
        )
        xi_samples = np.array(
            [
                [x_star[0] + d1, x_star[1] + d2]
                for d1 in np.linspace(-2.0, 3.0, 4)
                for d2 in np.linspace(-2.0, 3.0, 4)
            ]
        )
        diag = obstruction_svd_diagnostic(plant.internal_drift, e_grid, xi_samples, affine_dim=6)
        self.assertGreater(diag["eckart_young_tail_frobenius"], 0.0)
        self.assertGreater(diag["singular_values"][6], 1e-8)

    def test_invertible_coupling_chart_exact_inverse_and_det_one(self):
        torch.manual_seed(7)
        plant = QuadrupleTank()
        chart = InvertibleCouplingChart(plant.chart().matrix, internal_dim=2, width=12).double()
        with torch.no_grad():
            for p in chart.parameters():
                p.normal_(0.0, 0.2)
        x = torch.tensor(plant.equilibrium([3.0, 3.0]), dtype=torch.float64)
        z = chart.encode(x)
        x_rec = chart.decode(z)
        torch.testing.assert_close(x_rec, x, atol=1e-12, rtol=1e-12)
        jac = torch.autograd.functional.jacobian(chart.encode, x)
        self.assertAlmostEqual(float(torch.linalg.det(jac)), 1.0, places=10)

    def test_contracting_internal_symmetric_jacobian_bound(self):
        torch.manual_seed(4)
        law = ContractingInternal(2, 2, np.diag([0.04, 0.06]), residual_fraction=0.85).double()
        with torch.no_grad():
            law.v.normal_()
            law.w.normal_()
        eta = torch.tensor([0.2, -0.1], dtype=torch.float64, requires_grad=True)
        xi = torch.tensor([0.3, 0.4], dtype=torch.float64)
        jac = torch.autograd.functional.jacobian(lambda e: law(e[None], xi[None])[0], eta).detach().numpy()
        sym = 0.5 * (jac + jac.T)
        self.assertLessEqual(np.linalg.eigvalsh(sym)[-1], -law.contraction_rate_lower_bound + 1e-12)

    def test_structured_net_and_ae_diagnostics(self):
        torch.manual_seed(2)
        plant = QuadrupleTank()
        x_star = plant.equilibrium([3.0, 3.0])
        snet = StructuredNormalFormNet(plant.chart().matrix, 2, 2, np.diag([0.05, 0.06]), width=12).double()
        diag = sampled_structure_diagnostics(snet, x_star[None, :], physical_gain=plant.gain())
        self.assertLess(diag["max_reconstruction_error"], 1e-12)
        self.assertLess(diag["max_cycle_jacobian_residual"], 1e-11)
        self.assertLess(diag["max_internal_symmetric_eigenvalue"], -snet.internal.contraction_rate_lower_bound + 1e-10)

        ae = NormalFormAE(4, 2, 2, width=8).double()
        z = torch.randn(1, 4, dtype=torch.float64)
        torch.testing.assert_close(
            ae.latent_rhs(z, torch.zeros(1, 2, dtype=torch.float64))[:, :2],
            ae.latent_rhs(z, torch.ones(1, 2, dtype=torch.float64))[:, :2],
        )

    def test_oscillator_portability_and_verification_conjugacy(self):
        osc = FeedbackLinearizableOscillator(a=2.0)
        x = np.array([0.4, 0.5])
        np.testing.assert_allclose(osc.decode(osc.encode(x)), x, atol=1e-12)

        a_mat = np.array([[0.85, 0.05], [-0.02, 0.90]])
        p_phys = solve_discrete_lyapunov(a_mat)
        s = np.array([[1.0, -0.4], [0.0, 1.0]])
        p_z = conjugate_metric(p_phys, s)
        a_z = s @ a_mat @ np.linalg.inv(s)
        b_phys = quadratic_local_bound([a_mat], p_phys)
        b_z = quadratic_local_bound([a_z], p_z)
        self.assertAlmostEqual(b_phys["max_sampled_p_norm"], b_z["max_sampled_p_norm"], places=12)

        self.assertTrue(residual_tube(0.9, 0.001, 0.02)["invariant"])
        self.assertFalse(residual_tube(0.9, 0.003, 0.02)["invariant"])
        y = rollout(lambda state, u: state + u, np.array([1.0]), np.ones((3, 1)))
        np.testing.assert_allclose(y[:, 0], [1, 2, 3, 4])
        gain, ci = paired_bootstrap(np.array([1.0, 1.2, 1.1]), np.array([0.9, 1.0, 1.0]), seed=0)
        self.assertGreater(gain, 0.0)
        self.assertLess(ci[0], ci[1])
        mu, sd = fit_scale(np.array([[1.0, 2.0], [3.0, 2.0]]))
        np.testing.assert_allclose(mu, [2.0, 2.0])
        np.testing.assert_allclose(sd, [1.0, 1.0])
        model = RidgeDynamics("linear", 1e-4).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [1.0]]), np.array([[1.0], [2.0]]))
        self.assertAlmostEqual(float(model.step(np.array([2.0]), np.array([1.0]))[0]), 3.0, places=3)


if __name__ == "__main__":
    unittest.main()
