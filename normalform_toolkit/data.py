"""Trajectory data contracts, leak-free splits, and train-only normalization.

A core lesson from the original powerplant prototype audit is that random
transition splitting and whole-record standardization leak future states
across adjacent samples. Every experiment in this toolkit enforces:
  1. Explicit (x, u, dt) alignment: x[k] is state at t_k, u[k] is held on
     [t_k, t_{k+1}), so len(x) == len(u) + 1.
  2. Chronological splits separated by non-empty embargo gaps (or completely
     independent provider trajectories).
  3. Normalization statistics fitted strictly on the training partition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class Trajectory:
    """Uniformly sampled fully observed state-input trajectory.

    Attributes:
        x: State array of shape ``(N + 1, n_x)`` with finite entries.
        u: Zero-order-hold input array of shape ``(N, n_u)`` with finite entries.
        dt: Strictly positive sampling period (seconds).
        label: Optional human-readable identifier (e.g. ``"train_seed_0"``).
    """

    x: np.ndarray
    u: np.ndarray
    dt: float
    label: str = ""

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=np.float64)
        u = np.asarray(self.u, dtype=np.float64)
        if x.ndim != 2 or u.ndim != 2 or len(x) != len(u) + 1:
            raise ValueError(
                f"Expected x shape (N+1, n_x) and u shape (N, n_u); got {x.shape} and {u.shape}"
            )
        if len(u) < 1 or not np.isfinite(x).all() or not np.isfinite(u).all():
            raise ValueError("Trajectory must be nonempty and contain only finite values")
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"Sampling period dt must be finite and positive; got {self.dt}")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "u", u)

    @property
    def n_steps(self) -> int:
        return int(len(self.u))

    @property
    def state_dim(self) -> int:
        return int(self.x.shape[1])

    @property
    def input_dim(self) -> int:
        return int(self.u.shape[1])

    @property
    def time(self) -> np.ndarray:
        return np.arange(len(self.x), dtype=np.float64) * self.dt


@dataclass(frozen=True)
class ChannelScaler:
    """Affine per-channel standardization fitted strictly on training data."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, array: np.ndarray) -> np.ndarray:
        return (np.asarray(array, dtype=np.float64) - self.mean) / self.std

    def inverse_transform(self, array: np.ndarray) -> np.ndarray:
        return np.asarray(array, dtype=np.float64) * self.std + self.mean


def chronological_split(
    traj: Trajectory,
    train_end: int,
    val_start: int,
    val_end: int,
    test_start: int,
) -> tuple[Trajectory, Trajectory, Trajectory]:
    """Partition a single trajectory chronologically with explicit embargo gaps.

    Requires ``1 <= train_end < val_start < val_end < test_start < N``.
    The intervals ``[train_end, val_start)`` and ``[val_end, test_start)`` are
    discarded as embargoes so correlated transient windows never cross splits.
    Whenever separate experimental runs exist, prefer holding out entire runs.
    """
    n = traj.n_steps
    if not (1 <= train_end < val_start < val_end < test_start < n):
        raise ValueError(
            "Require strictly ordered nonempty partitions and embargo gaps: "
            f"1 <= {train_end} < {val_start} < {val_end} < {test_start} < {n}"
        )

    def _slice(start: int, stop: int, tag: str) -> Trajectory:
        lbl = f"{traj.label}_{tag}" if traj.label else tag
        return Trajectory(traj.x[start : stop + 1], traj.u[start:stop], traj.dt, label=lbl)

    return _slice(0, train_end, "train"), _slice(val_start, val_end, "val"), _slice(test_start, n, "test")


def make_transitions(trajectories: Sequence[Trajectory]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack ``(x_k, u_k, x_{k+1})`` transition triples from one or more trajectories."""
    if not trajectories:
        raise ValueError("At least one trajectory is required")
    dt = trajectories[0].dt
    nx, nu = trajectories[0].state_dim, trajectories[0].input_dim
    if any(t.dt != dt or t.state_dim != nx or t.input_dim != nu for t in trajectories):
        raise ValueError("All trajectories must share identical state/input dimensions and dt")
    x_k = np.concatenate([t.x[:-1] for t in trajectories], axis=0)
    u_k = np.concatenate([t.u for t in trajectories], axis=0)
    x_next = np.concatenate([t.x[1:] for t in trajectories], axis=0)
    return x_k, u_k, x_next


def fit_scale(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel ``(mean, std)`` strictly from training samples.

    Constant channels (std < 1e-12) receive unit scale to avoid division by zero.
    """
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected at least two finite 2D training rows")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-12] = 1.0
    return mean, std


def fit_scaler(x_train: np.ndarray) -> ChannelScaler:
    """Return a reusable ``ChannelScaler`` fitted strictly on training data."""
    mean, std = fit_scale(x_train)
    return ChannelScaler(mean=mean, std=std)
