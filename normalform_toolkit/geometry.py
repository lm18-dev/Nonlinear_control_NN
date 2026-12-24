"""Differential-geometric diagnostics, exact charts, and affine-obstruction checks.

Implements numerical checks aligned with the Nonlinear Control Systems theory:
  - Invertible linear charts ``LinearChart`` and exact Jacobian/input-annihilation diagnostics.
  - Lie brackets ``[g1, g2]`` and Frobenius involutivity rank diagnostics (Isidori Ch. 1;
    Course Notes Sec. 18).
  - Eckart-Young rank-6 singular-value diagnostic for the quadruple-tank affine
    internal-dynamics obstruction (Theorem 3.1).

Note: Finite-point checks are diagnostics, never domain-wide formal proofs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class LinearChart:
    """Invertible linear coordinate chart ``z = T x = (eta, xi)``.

    The first ``internal_dim`` rows define internal coordinates ``eta``;
    the remaining rows define external coordinates ``xi``.
    """

    matrix: np.ndarray
    internal_dim: int

    def __post_init__(self) -> None:
        t = np.asarray(self.matrix, dtype=np.float64)
        if t.ndim != 2 or t.shape[0] != t.shape[1] or not (0 < self.internal_dim < len(t)):
            raise ValueError("Chart must be square with nonempty internal and external blocks")
        if not np.isfinite(t).all() or np.linalg.matrix_rank(t) != len(t):
            raise ValueError("Chart matrix must be finite and nonsingular")
        object.__setattr__(self, "matrix", t)

    def encode(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return arr @ self.matrix.T if arr.ndim == 2 else self.matrix @ arr

    def decode(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim == 2:
            return np.linalg.solve(self.matrix, arr.T).T
        return np.linalg.solve(self.matrix, arr)


def check_chart(chart: LinearChart, gain: np.ndarray, states: np.ndarray) -> dict[str, float]:
    """Audit invertibility, reconstruction, ``D eta G``, and external gain ``D xi G``."""
    g = np.asarray(gain, dtype=np.float64)
    x = np.atleast_2d(np.asarray(states, dtype=np.float64))
    if g.ndim != 2 or g.shape[0] != len(chart.matrix) or x.shape[1] != len(chart.matrix):
        raise ValueError("Gain or state dimensions do not match chart")
    rec = chart.decode(chart.encode(x))
    s_chart = np.linalg.svd(chart.matrix, compute_uv=False)
    b_ext = chart.matrix[chart.internal_dim :] @ g
    s_ext = np.linalg.svd(b_ext, compute_uv=False)
    return {
        "minimum_singular_value": float(s_chart[-1]),
        "condition_number": float(s_chart[0] / s_chart[-1]),
        "det_jacobian": float(np.linalg.det(chart.matrix)),
        "max_reconstruction_error": float(np.max(np.linalg.norm(rec - x, axis=1))),
        "input_annihilation_error": float(np.linalg.norm(chart.matrix[: chart.internal_dim] @ g, 2)),
        "min_external_gain_sv": float(s_ext[-1]),
    }


def numerical_jacobian(func: Callable[[np.ndarray], np.ndarray], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Centered finite-difference Jacobian of ``func: R^n -> R^p`` at ``x``."""
    x0 = np.asarray(x, dtype=np.float64)
    n = len(x0)
    cols = []
    for i in range(n):
        step = np.zeros(n, dtype=np.float64)
        step[i] = eps
        cols.append((np.asarray(func(x0 + step), float) - np.asarray(func(x0 - step), float)) / (2.0 * eps))
    return np.column_stack(cols)


def lie_bracket(
    f: Callable[[np.ndarray], np.ndarray],
    g: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute the Lie bracket ``[f, g](x) = (dg/dx) f(x) - (df/dx) g(x)``."""
    x0 = np.asarray(x, dtype=np.float64)
    jf = numerical_jacobian(f, x0, eps=eps)
    jg = numerical_jacobian(g, x0, eps=eps)
    return jg @ np.asarray(f(x0), float) - jf @ np.asarray(g(x0), float)


def check_involutivity(
    vector_fields: list[Callable[[np.ndarray], np.ndarray]],
    x: np.ndarray,
    tol: float = 1e-8,
) -> dict[str, object]:
    """Check Frobenius involutivity of ``Delta = span{g_1, ..., g_m}`` at point ``x``.

    A smooth constant-rank distribution admits local input-annihilating coordinates
    ``D phi(x) G(x) = 0`` if and only if every pairwise Lie bracket ``[g_i, g_j](x)``
    lies inside ``Delta(x)`` (Isidori 1995, Theorem 1.4.1; Course Notes Sec. 18).
    """
    x0 = np.asarray(x, dtype=np.float64)
    basis = np.column_stack([np.asarray(vf(x0), float) for vf in vector_fields])
    base_rank = int(np.linalg.matrix_rank(basis, tol=tol))
    augmented = [basis]
    max_proj_residual = 0.0
    q, _ = np.linalg.qr(basis)
    for i in range(len(vector_fields)):
        for j in range(i + 1, len(vector_fields)):
            br = lie_bracket(vector_fields[i], vector_fields[j], x0)
            augmented.append(br[:, None])
            residual = float(np.linalg.norm(br - q @ (q.T @ br)))
            max_proj_residual = max(max_proj_residual, residual)
    aug_rank = int(np.linalg.matrix_rank(np.hstack(augmented), tol=tol))
    return {
        "base_rank": base_rank,
        "augmented_rank": aug_rank,
        "max_bracket_residual": max_proj_residual,
        "involutive_at_x": bool(aug_rank == base_rank and max_proj_residual <= tol),
    }


def obstruction_svd_diagnostic(
    internal_drift_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    e_grid: np.ndarray,
    xi_samples: np.ndarray,
    affine_dim: int = 6,
) -> dict[str, object]:
    """Compute the Eckart-Young singular-value tail for Theorem 3.1 (affine obstruction).

    Stacks ``q(e_i, xi_j)`` across common internal points ``e_i`` (rows) and
    distinct external outputs ``xi_j`` (columns). Any common-chart affine internal
    family in ``k`` internal coordinates has column-space rank at most ``k(k+1)``
    (``6`` for ``k = 2``). Strictly positive singular values beyond index ``affine_dim``
    provide a quantitative lower bound on common-chart affine approximation error.
    """
    e_pts = np.atleast_2d(np.asarray(e_grid, dtype=np.float64))
    xi_pts = np.atleast_2d(np.asarray(xi_samples, dtype=np.float64))
    cols = []
    for xi in xi_pts:
        col = np.concatenate([np.asarray(internal_drift_fn(e, xi), float) for e in e_pts])
        cols.append(col)
    q_mat = np.column_stack(cols)
    sv = np.linalg.svd(q_mat, compute_uv=False)
    tail = float(np.sqrt(np.sum(sv[affine_dim:] ** 2))) if len(sv) > affine_dim else 0.0
    rel_tail = tail / float(np.linalg.norm(sv)) if np.linalg.norm(sv) > 0 else 0.0
    return {
        "matrix_shape": q_mat.shape,
        "singular_values": sv,
        "rank_bound": affine_dim,
        "eckart_young_tail_frobenius": tail,
        "relative_tail": rel_tail,
    }
