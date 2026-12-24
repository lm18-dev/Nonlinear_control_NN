"""Transparent local stability diagnostics, Lyapunov arithmetic, and physical certificates.

Strictly separates:
  - **Numerical diagnostics** (finite-difference Jacobians, discrete Lyapunov matrices
    checked on finite parameter samples), from
  - **Conditional regional certificates** (Theorem 4.1 residual-tube arithmetic, exact
    coordinate-conjugacy metric pullbacks, and the physical quadruple-tank fixed-output
    zero-dynamics Lyapunov potential).
"""

from __future__ import annotations

from typing import Callable, Sequence
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as _scipy_dlyap

from .systems import QuadrupleTank


def residual_tube(rho: float, epsilon: float, radius: float) -> dict[str, float | bool]:
    """Evaluate Theorem 4.1 contraction-and-invariance arithmetic.

    Given a *certified* domain-wide inequality
        d(F(X), X*) <= rho * d(X, X*) + epsilon   with 0 <= rho < 1,
    the ball ``d(X, X*) <= radius`` is forward invariant iff ``epsilon <= (1 - rho) * radius``,
    yielding the ultimate attractive tube of radius ``epsilon / (1 - rho)``.

    Warning: This function checks the arithmetic only; it does NOT certify ``rho`` or ``epsilon``.
    """
    if not (0.0 <= rho < 1.0) or epsilon < 0.0 or radius <= 0.0:
        raise ValueError("Require rho in [0, 1), epsilon >= 0, and radius > 0")
    return {
        "ultimate_radius": float(epsilon / (1.0 - rho)),
        "invariant": bool(epsilon <= (1.0 - rho) * radius),
        "margin": float((1.0 - rho) * radius - epsilon),
    }


def sampled_jacobian(
    step_fn: Callable[..., np.ndarray],
    equilibrium: np.ndarray,
    *extra_args,
    h: float = 1e-5,
) -> dict[str, object]:
    """Centered finite-difference Jacobian of a sampled map at an equilibrium."""
    x = np.asarray(equilibrium, dtype=np.float64)
    n = len(x)
    cols = []
    for i in range(n):
        e_i = np.zeros(n, dtype=np.float64)
        e_i[i] = h
        f_plus = np.asarray(step_fn(x + e_i, *extra_args), dtype=np.float64)
        f_minus = np.asarray(step_fn(x - e_i, *extra_args), dtype=np.float64)
        cols.append((f_plus - f_minus) / (2.0 * h))
    jac = np.column_stack(cols)
    eigs = np.linalg.eigvals(jac)
    return {
        "jacobian": jac,
        "eigenvalues": eigs,
        "spectral_radius": float(np.max(np.abs(eigs))),
    }


def solve_discrete_lyapunov(a_mat: np.ndarray, q_mat: np.ndarray | None = None) -> np.ndarray:
    """Solve ``A^T P A - P = -Q`` for a Schur-stable matrix ``A``."""
    a = np.asarray(a_mat, dtype=np.float64)
    q = np.eye(len(a), dtype=np.float64) if q_mat is None else np.asarray(q_mat, dtype=np.float64)
    p = _scipy_dlyap(a.T, q)
    return 0.5 * (p + p.T)


def quadratic_local_bound(jacobians: Sequence[np.ndarray], p: np.ndarray) -> dict[str, float | bool]:
    """Evaluate induced P-norm ``||P^{1/2} A P^{-1/2}||_2`` across supplied Jacobians.

    Checking a finite list of Jacobians is a diagnostic screen, not a uniform
    continuous-parameter proof.
    """
    p_mat = np.asarray(p, dtype=np.float64)
    if p_mat.ndim != 2 or p_mat.shape[0] != p_mat.shape[1] or not np.allclose(p_mat, p_mat.T):
        raise ValueError("P must be square symmetric")
    if np.linalg.eigvalsh(p_mat)[0] <= 0.0:
        raise ValueError("P must be strictly positive definite")
    chol = np.linalg.cholesky(p_mat)
    chol_t = chol.T
    chol_t_inv = np.linalg.inv(chol_t)

    norms = []
    min_decrease_eigs = []
    for a_raw in jacobians:
        a = np.asarray(a_raw, dtype=np.float64)
        if a.shape != p_mat.shape:
            raise ValueError("Jacobian shape differs from P")
        transformed = chol_t @ a @ chol_t_inv
        norms.append(float(np.linalg.norm(transformed, 2)))
        decrease = p_mat - a.T @ p_mat @ a
        min_decrease_eigs.append(float(np.linalg.eigvalsh(0.5 * (decrease + decrease.T))[0]))

    return {
        "max_sampled_p_norm": max(norms),
        "min_lyapunov_decrease_eig": min(min_decrease_eigs),
        "local_sample_pass": bool(max(norms) < 1.0),
    }


def conjugate_metric(p_physical: np.ndarray, linear_chart_matrix: np.ndarray) -> np.ndarray:
    """Pull back physical quadratic metric ``P`` through ``z = S x``: ``P_z = S^{-T} P S^{-1}``.

    By coordinate conjugacy (Section 4.1), ``||S x||_{P_z} == ||x||_P`` identically, so
    an invertible chart alone leaves the physical certified region unchanged.
    """
    s_inv = np.linalg.inv(np.asarray(linear_chart_matrix, dtype=np.float64))
    pz = s_inv.T @ np.asarray(p_physical, dtype=np.float64) @ s_inv
    return 0.5 * (pz + pz.T)


def tank_zero_dynamics_potential(
    plant: QuadrupleTank,
    h_upper: np.ndarray,
    xi_fixed: np.ndarray,
) -> dict[str, float]:
    """Exact physical fixed-output zero-dynamics Lyapunov function for the quadruple tank.

    For ``gamma1 + gamma2 > 1`` and admissible ``xi_fixed``, defines
        V(H; H*) = sum_{i=3,4} P_ii * integral_{H_i*}^{H_i} [F_i(s) - F_i(H_i*)] ds
    whose time derivative along fixed-output zero dynamics satisfies
        V_dot = -(F(H) - F(H*))^T (P C) (F(H) - F(H*)) < 0   for H != H*.
    Any trajectory starting with ``V < V_boundary`` remains strictly positive and
    converges exponentially to ``H*(xi_fixed)``.
    """
    if plant.phase_margin <= 0.0:
        raise ValueError("Physical minimum-phase Lyapunov certificate requires gamma1 + gamma2 > 1")
    h_u = np.asarray(h_upper, dtype=np.float64)
    h_star = plant.upper_equilibrium_for_output(xi_fixed)
    c1, c2 = plant.shear_coefficients()
    c_mat = np.array(
        [
            [1.0 / plant.area[2], c2 / plant.area[1]],
            [c1 / plant.area[0], 1.0 / plant.area[3]],
        ],
        dtype=np.float64,
    )
    p_diag = np.array([c_mat[1, 0], c_mat[0, 1]], dtype=np.float64)
    pc = np.diag(p_diag) @ c_mat

    k_flow = np.array([plant.outlet[2], plant.outlet[3]], dtype=np.float64) * np.sqrt(2.0 * plant.gravity)
    f_h = k_flow * np.sqrt(np.maximum(h_u, 0.0))
    f_star = k_flow * np.sqrt(h_star)

    # Exact antiderivative of (k*sqrt(s) - f_star) from h_star to h:
    # (2/3)*k*(h^(3/2) - h_star^(3/2)) - f_star*(h - h_star)
    integrals = (2.0 / 3.0) * k_flow * (np.maximum(h_u, 0.0) ** 1.5 - h_star ** 1.5) - f_star * (h_u - h_star)
    v_val = float(np.dot(p_diag, integrals))
    v_boundary = float(np.min(p_diag * f_star * h_star / 3.0))
    df = f_h - f_star
    v_dot = float(-df @ pc @ df)
    return {
        "V": v_val,
        "V_dot": v_dot,
        "V_boundary": v_boundary,
        "inside_positive_sublevel": bool(v_val < v_boundary),
        "pc_min_eigenvalue": float(np.linalg.eigvalsh(0.5 * (pc + pc.T))[0]),
    }
