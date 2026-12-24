"""Open-loop forecast metrics, horizon evaluations, and paired scenario bootstrap."""

from __future__ import annotations

from typing import Callable, Sequence
import numpy as np

from .data import Trajectory


def per_channel_rmse(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Compute per-channel root-mean-square error in physical units."""
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2:
        raise ValueError(f"Incompatible shapes {p.shape} vs {y.shape}")
    return np.sqrt(np.mean((p - y) ** 2, axis=0))


def normalized_rmse(pred: np.ndarray, truth: np.ndarray, fit_scale: np.ndarray) -> float:
    """Mean across channels of RMSE divided by training-set channel standard deviation."""
    s = np.asarray(fit_scale, dtype=np.float64)
    rmse = per_channel_rmse(pred, truth)
    if len(s) != len(rmse) or np.any(s <= 0.0):
        raise ValueError("fit_scale must be strictly positive with one entry per state channel")
    return float(np.mean(rmse / s))


def rollout(
    step_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    commands: np.ndarray,
) -> np.ndarray:
    """Free-running open-loop simulation initialized once at ``x0``."""
    xs = [np.asarray(x0, dtype=np.float64).copy()]
    for u in np.asarray(commands, dtype=np.float64):
        nxt = np.asarray(step_fn(xs[-1], u), dtype=np.float64)
        if nxt.shape != xs[0].shape or not np.isfinite(nxt).all():
            raise ValueError("Model step returned nonfinite or mismatched state shape")
        xs.append(nxt)
    return np.asarray(xs, dtype=np.float64)


def evaluate_horizons(
    step_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    trajectories: Sequence[Trajectory],
    fit_scale: np.ndarray,
    horizons: Sequence[int] = (1, 5, 10),
) -> dict[str, object]:
    """Evaluate non-overlapping endpoint windows at each horizon plus full-run rollout."""
    results: dict[str, object] = {}
    for h in horizons:
        preds, truths = [], []
        per_traj_scores = []
        for traj in trajectories:
            t_preds, t_truths = [], []
            for start in range(0, traj.n_steps - h + 1, h):
                path = rollout(step_fn, traj.x[start], traj.u[start : start + h])
                t_preds.append(path[-1])
                t_truths.append(traj.x[start + h])
            p_arr, y_arr = np.asarray(t_preds), np.asarray(t_truths)
            preds.append(p_arr)
            truths.append(y_arr)
            per_traj_scores.append(normalized_rmse(p_arr, y_arr, fit_scale))
        results[f"{h}_step_pooled_nrmse"] = normalized_rmse(np.vstack(preds), np.vstack(truths), fit_scale)
        results[f"{h}_step_per_traj"] = np.asarray(per_traj_scores, dtype=np.float64)

    full_preds, full_truths, full_per_traj = [], [], []
    for traj in trajectories:
        path = rollout(step_fn, traj.x[0], traj.u)
        full_preds.append(path[1:])
        full_truths.append(traj.x[1:])
        full_per_traj.append(normalized_rmse(path[1:], traj.x[1:], fit_scale))
    results["full_run_pooled_nrmse"] = normalized_rmse(np.vstack(full_preds), np.vstack(full_truths), fit_scale)
    results["full_run_per_traj"] = np.asarray(full_per_traj, dtype=np.float64)
    return results


def paired_bootstrap(
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
    *,
    seed: int = 0,
    replicates: int = 5000,
) -> tuple[float, tuple[float, float]]:
    """Paired mean relative improvement ``(baseline - candidate) / baseline`` and 95% CI.

    Positive values mean ``candidate`` achieved lower error than ``baseline``.
    Each entry MUST correspond to an independent experimental unit (plant or scenario).
    """
    a = np.asarray(baseline_scores, dtype=np.float64)
    b = np.asarray(candidate_scores, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2 or np.any(a <= 0.0):
        raise ValueError("Need 1D paired positive scenario scores of length >= 2")
    gain = (a - b) / a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gain), size=(replicates, len(gain)))
    draws = gain[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(gain.mean()), (float(lo), float(hi))
