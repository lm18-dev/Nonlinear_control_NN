"""Sample-and-hold physical closed-loop controllers with clipping and anti-windup.

Implements matched control laws for fair closed-loop trials:
  1. ``PIController`` — direct physical output PI with conditional anti-windup.
  2. ``FeedbackLinearizationPIController`` — regularized inverse cancellation
     ``u = B_hat^+ (v - a_hat)`` with outer PI tracking and optional
     internal-coordinate error feedback (to test whether a learned internal chart
     actually improves physical closed-loop tracking).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class PIController:
    """Sample-and-hold PI controller with saturation and conditional anti-windup."""

    kp: np.ndarray
    ki: np.ndarray
    u_min: np.ndarray
    u_max: np.ndarray
    integral: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))

    def reset(self) -> None:
        self.integral = np.zeros_like(self.integral, dtype=np.float64)

    def command(
        self,
        error: np.ndarray,
        dt: float,
        feedforward: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        e = np.asarray(error, dtype=np.float64)
        ff = np.zeros_like(e) if feedforward is None else np.asarray(feedforward, dtype=np.float64)
        raw = ff - np.asarray(self.kp, float) * e - np.asarray(self.ki, float) * self.integral
        clipped = np.clip(raw, self.u_min, self.u_max)
        # Conditional anti-windup: halt integration only when error drives deeper into saturation
        moving_out = ((raw <= self.u_min) & (e > 0.0)) | ((raw >= self.u_max) & (e < 0.0))
        self.integral = self.integral + dt * np.where(moving_out, 0.0, e)
        return clipped, bool(np.any(clipped != raw))


@dataclass
class FeedbackLinearizationPIController:
    """Model-based external feedback linearization with PI + optional internal feedback.

    Computes virtual external command:
        v = -kp * (y - r) - ki * z_int - k_eta * internal_error(x, r)
    and solves Tikhonov-regularized input inversion:
        u_raw = (B^T B + reg * I)^{-1} B^T (v - a(x))
    before applying actuator limits and conditional anti-windup.
    """

    drift_fn: Callable[[np.ndarray], np.ndarray]
    gain_fn: Callable[[np.ndarray], np.ndarray]
    kp: np.ndarray
    ki: np.ndarray
    u_min: np.ndarray
    u_max: np.ndarray
    integral: np.ndarray
    reg: float = 1e-6
    internal_feedback_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    k_eta: float = 0.0

    def command(
        self,
        state: np.ndarray,
        output: np.ndarray,
        reference: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, bool]:
        e_y = np.asarray(output, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
        v = -np.asarray(self.kp, float) * e_y - np.asarray(self.ki, float) * self.integral
        if self.internal_feedback_fn is not None and self.k_eta != 0.0:
            v = v - self.k_eta * np.asarray(self.internal_feedback_fn(state, reference), dtype=np.float64)
        a_hat = np.asarray(self.drift_fn(state), dtype=np.float64)
        b_hat = np.asarray(self.gain_fn(state), dtype=np.float64)
        lhs = b_hat.T @ b_hat + self.reg * np.eye(b_hat.shape[1], dtype=np.float64)
        raw = np.linalg.solve(lhs, b_hat.T @ (v - a_hat))
        clipped = np.clip(raw, self.u_min, self.u_max)
        is_clipped = bool(np.any(clipped != raw))
        # Per-channel conditional anti-windup: halt integration only on saturated channels
        # whose error would drive the raw command further outside [u_min, u_max].
        moving_out = ((raw <= self.u_min) & (e_y > 0.0)) | ((raw >= self.u_max) & (e_y < 0.0))
        self.integral = self.integral + dt * np.where(moving_out, 0.0, e_y)
        return clipped, is_clipped


def simulate_hold(
    rhs: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    commands: np.ndarray,
    dt: float,
    *,
    max_step: float | None = None,
) -> np.ndarray:
    """Integrate a sequence of held commands on the physical ODE without state resets."""
    x = np.asarray(x0, dtype=np.float64).copy()
    out = [x.copy()]
    for u in np.asarray(commands, dtype=np.float64):
        sol = solve_ivp(
            lambda _t, y: rhs(y, u),
            (0.0, dt),
            x,
            rtol=1e-9,
            atol=1e-11,
            max_step=dt if max_step is None else max_step,
        )
        if not sol.success or not np.isfinite(sol.y[:, -1]).all():
            raise RuntimeError(f"Physical integration failed: {sol.message}")
        x = sol.y[:, -1]
        out.append(x.copy())
    return np.asarray(out, dtype=np.float64)


def simulate_closed_loop(
    rhs: Callable[[np.ndarray, np.ndarray], np.ndarray],
    output_fn: Callable[[np.ndarray], np.ndarray],
    policy: Callable[[np.ndarray, np.ndarray, np.ndarray, float], tuple[np.ndarray, bool]],
    x0: np.ndarray,
    references: np.ndarray,
    dt: float,
) -> dict[str, object]:
    """Run a sample-and-hold closed-loop simulation and log states, commands, and clipping."""
    x = np.asarray(x0, dtype=np.float64).copy()
    refs = np.asarray(references, dtype=np.float64)
    states = [x.copy()]
    outputs = [np.asarray(output_fn(x), dtype=np.float64).copy()]
    commands = []
    clipped_flags = []

    for ref in refs:
        y = np.asarray(output_fn(x), dtype=np.float64)
        u, clipped = policy(x, y, ref, dt)
        sol = solve_ivp(lambda _t, s: rhs(s, u), (0.0, dt), x, rtol=1e-9, atol=1e-11)
        if not sol.success or not np.isfinite(sol.y[:, -1]).all():
            raise RuntimeError(f"Closed-loop physical integration failed: {sol.message}")
        x = sol.y[:, -1]
        states.append(x.copy())
        outputs.append(np.asarray(output_fn(x), dtype=np.float64).copy())
        commands.append(np.asarray(u, dtype=np.float64).copy())
        clipped_flags.append(bool(clipped))

    st_arr = np.asarray(states, dtype=np.float64)
    out_arr = np.asarray(outputs, dtype=np.float64)
    cmd_arr = np.asarray(commands, dtype=np.float64)
    err = out_arr[1:] - refs
    return {
        "time": np.arange(len(st_arr), dtype=np.float64) * dt,
        "states": st_arr,
        "outputs": out_arr,
        "commands": cmd_arr,
        "references": refs,
        "clipped_steps": int(sum(clipped_flags)),
        "clipped_mask": np.asarray(clipped_flags, dtype=bool),
        "output_rmse": float(np.sqrt(np.mean(err ** 2))),
        "per_output_rmse": np.sqrt(np.mean(err ** 2, axis=0)),
        "final_window_rmse": float(np.sqrt(np.mean(err[-max(1, len(err) // 5) :] ** 2))),
    }
