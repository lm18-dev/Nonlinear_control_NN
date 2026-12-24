"""Simple, strong, reproducible discrete-time baselines.

Always benchmark neural normal-form architectures against:
  1. Persistence: x_{k+1} = x_k
  2. Linear affine ridge: x_{k+1} = x_k + W [1, x_k, u_k]^T
  3. Generic nonlinear-feature ridge: quadratic, trigonometric, and bilinear terms
  4. Physics-matched feature ridge (optional, e.g. sqrt(max(x, 0)) for gravity flow)
"""

from __future__ import annotations

from typing import Literal, Sequence
import numpy as np

FeatureMode = Literal["linear", "nonlinear", "sqrt"]


def feature_library(
    x: np.ndarray,
    u: np.ndarray,
    mode: FeatureMode | bool = "linear",
) -> np.ndarray:
    """Build regression features ``Phi(x, u)``.

    Accepts ``mode`` in ``{"linear", "nonlinear", "sqrt"}`` or bool
    (``False -> "linear"``, ``True -> "nonlinear"``).
    """
    if isinstance(mode, bool):
        mode = "nonlinear" if mode else "linear"
    x_arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    u_arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
    if len(x_arr) != len(u_arr):
        raise ValueError("State and input row counts must match")
    blocks = [np.ones((len(x_arr), 1)), x_arr, u_arr]
    if mode == "nonlinear":
        blocks.extend(
            [
                x_arr * x_arr,
                np.sin(x_arr),
                np.cos(x_arr),
                x_arr[:, :, None] * u_arr[:, None, :],
            ]
        )
    elif mode == "sqrt":
        blocks.extend([np.sqrt(np.maximum(x_arr, 0.0))])
    elif mode != "linear":
        raise ValueError(f"Unknown feature mode: {mode!r}")
    return np.concatenate([b.reshape(len(x_arr), -1) for b in blocks], axis=1)


class PersistenceDynamics:
    """Zero-increment baseline ``x[k+1] = x[k]``."""

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64).copy()


class RidgeDynamics:
    """Discrete increment model ``x[k+1] = x[k] + Phi(x[k], u[k]) W``."""

    def __init__(self, mode: FeatureMode | bool = "linear", alpha: float = 1e-3):
        if isinstance(mode, bool):
            mode = "nonlinear" if mode else "linear"
        self.mode: FeatureMode = mode
        self.alpha = float(alpha)
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, u: np.ndarray, x_next: np.ndarray) -> "RidgeDynamics":
        x_a = np.asarray(x, dtype=np.float64)
        u_a = np.asarray(u, dtype=np.float64)
        y_a = np.asarray(x_next, dtype=np.float64)
        if x_a.shape != y_a.shape or len(x_a) != len(u_a) or self.alpha < 0.0:
            raise ValueError("Invalid transition shapes or negative ridge penalty")
        phi = feature_library(x_a, u_a, self.mode)
        reg = np.eye(phi.shape[1], dtype=np.float64) * self.alpha
        reg[0, 0] = 0.0  # Never penalize the constant intercept term
        self.weights = np.linalg.solve(phi.T @ phi + reg, phi.T @ (y_a - x_a))
        return self

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Fit RidgeDynamics before calling step()")
        x_a = np.asarray(x, dtype=np.float64)
        return x_a + (feature_library(x_a, u, self.mode) @ self.weights)[0]

    def predict_batch(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Fit RidgeDynamics before calling predict_batch()")
        x_a = np.asarray(x, dtype=np.float64)
        return x_a + feature_library(x_a, u, self.mode) @ self.weights


def select_ridge_model(
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray, np.ndarray],
    scale: np.ndarray,
    *,
    mode: FeatureMode = "linear",
    alphas: Sequence[float] = (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0),
) -> tuple[RidgeDynamics, float, float]:
    """Select the ridge regularization strength strictly on validation NRMSE."""
    from .metrics import normalized_rmse

    best_score = float("inf")
    best_alpha = float(alphas[0])
    best_model = None
    for alpha in alphas:
        candidate = RidgeDynamics(mode=mode, alpha=alpha).fit(*train)
        pred = candidate.predict_batch(val[0], val[1])
        score = normalized_rmse(pred, val[2], scale)
        if score < best_score:
            best_score, best_alpha, best_model = score, float(alpha), candidate
    assert best_model is not None
    return best_model, best_alpha, best_score
