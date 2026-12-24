"""Portable nonlinear plant definitions and deterministic simulation helpers.

To adapt this toolkit to your own control system, subclass ``NonlinearSystem``
(implementing ``drift``, ``gain``, and ``output``) or load measured trajectories
directly into ``Trajectory(x, u, dt)``.

Included benchmark plants:
  1. ``QuadrupleTank`` — Johansson (2000) four-tank process with adjustable
     minimum-phase (gamma1 + gamma2 > 1) and nonminimum-phase (gamma1 + gamma2 < 1)
     regimes, exact physical input-annihilating shear, and shifted-plant generator.
  2. ``FeedbackLinearizableOscillator`` — Section 19.2 worked example from Prof.
     Andrea Bisoffi's Nonlinear Control Systems course notes
     (x1_dot = a sin(x2), x2_dot = -x1^2 + u),
     demonstrating portability to an unrelated nonlinear system with a nonlinear
     diffeomorphism z = (x1, a sin(x2)) on |x2| < pi/2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import numpy as np
from scipy.integrate import solve_ivp

from .data import Trajectory
from .geometry import LinearChart


class NonlinearSystem(Protocol):
    """Minimal contract for an input-affine continuous plant x_dot = f(x) + G(x) u."""

    state_dim: int
    input_dim: int
    output_dim: int
    state_names: tuple[str, ...]
    input_names: tuple[str, ...]
    state_units: str
    input_units: str

    def drift(self, x: np.ndarray) -> np.ndarray: ...
    def gain(self, x: np.ndarray | None = None) -> np.ndarray: ...
    def rhs(self, x: np.ndarray, u: np.ndarray) -> np.ndarray: ...
    def output(self, x: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class QuadrupleTank:
    """Johansson (2000) quadruple-tank benchmark plant.

    States ``h = (h1, h2, h3, h4)`` are liquid levels in cm (strictly positive);
    inputs ``u = (v1, v2)`` are pump voltages in V; measured controlled outputs
    are the lower tank levels ``y = (h1, h2)``.

    Zero-dynamics phase regime:
      - ``gamma1 + gamma2 > 1``: minimum phase (default ``(0.70, 0.60)``).
      - ``gamma1 + gamma2 < 1``: nonminimum phase (e.g. ``(0.43, 0.34)``).
    """

    area: tuple[float, float, float, float] = (28.0, 32.0, 28.0, 32.0)
    outlet: tuple[float, float, float, float] = (0.071, 0.057, 0.071, 0.057)
    pump: tuple[float, float] = (3.33, 3.35)
    gamma: tuple[float, float] = (0.70, 0.60)
    gravity: float = 981.0
    u_min: tuple[float, float] = (1.5, 1.5)
    u_max: tuple[float, float] = (4.5, 4.5)

    state_dim: int = 4
    input_dim: int = 2
    output_dim: int = 2
    state_names: tuple[str, ...] = ("h1", "h2", "h3", "h4")
    input_names: tuple[str, ...] = ("v1", "v2")
    state_units: str = "cm"
    input_units: str = "V"

    @classmethod
    def nonminimum_phase(cls) -> "QuadrupleTank":
        """Return Johansson's published nonminimum-phase valve configuration."""
        return cls(pump=(3.14, 3.29), gamma=(0.43, 0.34))

    def perturbed(
        self,
        *,
        area_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        outlet_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        pump_scale: tuple[float, float] = (1.0, 1.0),
        gamma_delta: tuple[float, float] = (0.0, 0.0),
    ) -> "QuadrupleTank":
        """Create a parameter-shifted plant for robustness and generalization studies."""
        return QuadrupleTank(
            area=tuple(a * s for a, s in zip(self.area, area_scale)),
            outlet=tuple(a * s for a, s in zip(self.outlet, outlet_scale)),
            pump=tuple(k * s for k, s in zip(self.pump, pump_scale)),
            gamma=tuple(g + d for g, d in zip(self.gamma, gamma_delta)),
            gravity=self.gravity,
            u_min=self.u_min,
            u_max=self.u_max,
        )

    @property
    def phase_margin(self) -> float:
        """``gamma1 + gamma2 - 1``: positive implies minimum phase, negative nonminimum phase."""
        return float(self.gamma[0] + self.gamma[1] - 1.0)

    def gain(self, x: np.ndarray | None = None) -> np.ndarray:
        """Constant physical input matrix ``G`` of shape ``(4, 2)``."""
        a = self.area
        k1, k2 = self.pump
        g1, g2 = self.gamma
        return np.array(
            [
                [g1 * k1 / a[0], 0.0],
                [0.0, g2 * k2 / a[1]],
                [0.0, (1.0 - g2) * k2 / a[2]],
                [(1.0 - g1) * k1 / a[3], 0.0],
            ],
            dtype=np.float64,
        )

    def outflow(self, h: np.ndarray) -> np.ndarray:
        """Torricelli gravity outflows ``F_i(h_i) = a_i sqrt(2 g h_i)``."""
        h_pos = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
        return np.asarray(self.outlet, dtype=np.float64) * np.sqrt(2.0 * self.gravity * h_pos)

    def drift(self, h: np.ndarray) -> np.ndarray:
        q = self.outflow(h)
        a = self.area
        return np.array(
            [
                (-q[0] + q[2]) / a[0],
                (-q[1] + q[3]) / a[1],
                -q[2] / a[2],
                -q[3] / a[3],
            ],
            dtype=np.float64,
        )

    def rhs(self, h: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.drift(h) + self.gain() @ np.asarray(u, dtype=np.float64)

    def output(self, h: np.ndarray) -> np.ndarray:
        arr = np.asarray(h, dtype=np.float64)
        return arr[..., :2]

    def shear_coefficients(self) -> tuple[float, float]:
        """Return exact input-annihilating shear coefficients ``(c1, c2)``."""
        g = self.gain()
        c2 = float(g[2, 1] / g[1, 1])
        c1 = float(g[3, 0] / g[0, 0])
        return c1, c2

    def chart(self) -> LinearChart:
        """Exact physical input-invariant chart ``z = (e1, e2, h1, h2)``.

        Satisfies ``D e G = 0`` identically and ``det(DT) = 1``.
        """
        c1, c2 = self.shear_coefficients()
        matrix = np.array(
            [
                [0.0, -c2, 1.0, 0.0],
                [-c1, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return LinearChart(matrix=matrix, internal_dim=2)

    def equilibrium(self, u: np.ndarray) -> np.ndarray:
        """Exact steady-state heights ``h*(u)`` for constant pump voltages ``u``."""
        k1, k2 = self.pump
        g1, g2 = self.gamma
        a = self.outlet
        v1, v2 = map(float, u)
        return np.array(
            [
                ((g1 * k1 * v1 + (1.0 - g2) * k2 * v2) / a[0]) ** 2,
                ((g2 * k2 * v2 + (1.0 - g1) * k1 * v1) / a[1]) ** 2,
                (((1.0 - g2) * k2 * v2) / a[2]) ** 2,
                (((1.0 - g1) * k1 * v1) / a[3]) ** 2,
            ],
            dtype=np.float64,
        ) / (2.0 * self.gravity)

    def steady_voltage_for_output(self, target_y: np.ndarray) -> np.ndarray:
        """Solve ``N u* = (F1(r1), F2(r2))`` for the unique steady voltage at lower-tank target ``r``."""
        k1, k2 = self.pump
        g1, g2 = self.gamma
        n_mat = np.array(
            [
                [g1 * k1, (1.0 - g2) * k2],
                [(1.0 - g1) * k1, g2 * k2],
            ],
            dtype=np.float64,
        )
        r = np.asarray(target_y, dtype=np.float64)
        rhs = np.array(
            [
                self.outlet[0] * np.sqrt(2.0 * self.gravity * r[0]),
                self.outlet[1] * np.sqrt(2.0 * self.gravity * r[1]),
            ],
            dtype=np.float64,
        )
        return np.linalg.solve(n_mat, rhs)

    def upper_equilibrium_for_output(self, xi: np.ndarray) -> np.ndarray:
        """Compute fixed-output upper-tank equilibrium ``H*(xi) = (h3*, h4*)``."""
        c1, c2 = self.shear_coefficients()
        c_mat = np.array(
            [
                [1.0 / self.area[2], c2 / self.area[1]],
                [c1 / self.area[0], 1.0 / self.area[3]],
            ],
            dtype=np.float64,
        )
        xi = np.asarray(xi, dtype=np.float64)
        f1 = self.outlet[0] * np.sqrt(2.0 * self.gravity * xi[0])
        f2 = self.outlet[1] * np.sqrt(2.0 * self.gravity * xi[1])
        b_vec = np.array([c2 * f2 / self.area[1], c1 * f1 / self.area[0]], dtype=np.float64)
        f_star = np.linalg.solve(c_mat, b_vec)
        if np.any(f_star <= 0.0):
            raise ValueError(f"Output {xi} does not admit a strictly positive upper equilibrium")
        return np.array(
            [
                (f_star[0] / (self.outlet[2] * np.sqrt(2.0 * self.gravity))) ** 2,
                (f_star[1] / (self.outlet[3] * np.sqrt(2.0 * self.gravity))) ** 2,
            ],
            dtype=np.float64,
        )

    def internal_drift(self, e: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """Exact physical internal drift ``q(e, xi) = D e f(T^{-1}(e, xi))``."""
        h = self.chart().decode(np.concatenate([e, xi]))
        return self.chart().matrix[:2] @ self.drift(h)


@dataclass(frozen=True)
class FeedbackLinearizableOscillator:
    """Section 19.2 worked example from Prof. Andrea Bisoffi's Nonlinear Control Systems notes.

    Continuous dynamics (on domain ``D_x = {x in R^2 : |x2| < pi/2}``):
        x1_dot = a * sin(x2)
        x2_dot = -x1^2 + u,    y = x1

    Exact feedback-linearizing diffeomorphism:
        z = T(x) = (x1, a * sin(x2)),   det(DT(x)) = a * cos(x2) != 0 on D_x.
    Exact feedback law:
        u = x1^2 + v / (a * cos(x2))  =>  z1_dot = z2,  z2_dot = v.
    """

    a: float = 2.0
    u_min: tuple[float] = (-6.0,)
    u_max: tuple[float] = (6.0,)

    state_dim: int = 2
    input_dim: int = 1
    output_dim: int = 1
    state_names: tuple[str, ...] = ("x1", "x2")
    input_names: tuple[str, ...] = ("u",)
    state_units: str = "rad"
    input_units: str = "N*m"

    def drift(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.array([self.a * np.sin(x[1]), -(x[0] ** 2)], dtype=np.float64)

    def gain(self, x: np.ndarray | None = None) -> np.ndarray:
        return np.array([[0.0], [1.0]], dtype=np.float64)

    def rhs(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.drift(x) + (self.gain() @ np.asarray(u, dtype=np.float64))

    def output(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)[..., :1]

    def encode(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.array([x[0], self.a * np.sin(x[1])], dtype=np.float64)

    def decode(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return np.array([z[0], np.arcsin(np.clip(z[1] / self.a, -0.999999, 0.999999))], dtype=np.float64)

    def feedback_linearizing_input(self, x: np.ndarray, v: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        u = x[0] ** 2 + v / (self.a * np.cos(x[1]))
        return np.clip(np.array([u], dtype=np.float64), self.u_min, self.u_max)


def simulate_system(
    plant: NonlinearSystem,
    x0: np.ndarray,
    commands: np.ndarray,
    dt: float,
    *,
    label: str = "",
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> Trajectory:
    """Integrate any ``NonlinearSystem`` under zero-order-hold commands."""
    x = np.asarray(x0, dtype=np.float64).copy()
    u_arr = np.asarray(commands, dtype=np.float64)
    states = [x.copy()]
    for u in u_arr:
        sol = solve_ivp(lambda _t, y: plant.rhs(y, u), (0.0, dt), x, rtol=rtol, atol=atol)
        if not sol.success or not np.isfinite(sol.y[:, -1]).all():
            raise RuntimeError(f"ODE integration failed: {sol.message}")
        x = sol.y[:, -1]
        states.append(x.copy())
    return Trajectory(np.asarray(states), u_arr, dt, label=label)


def generate_tank_trajectory(
    plant: QuadrupleTank | None = None,
    *,
    seed: int = 7,
    n_steps: int = 360,
    dt: float = 1.0,
    hold_steps: int = 12,
    u_range: tuple[float, float] = (2.3, 3.7),
    initial_perturbation: float = 0.35,
    label: str = "",
) -> Trajectory:
    """Generate a reproducible excitation trajectory for ``QuadrupleTank``."""
    plant = QuadrupleTank() if plant is None else plant
    rng = np.random.default_rng(seed)
    n_blocks = n_steps // hold_steps + 1
    u_blocks = rng.uniform(u_range[0], u_range[1], size=(n_blocks, 2))
    commands = np.repeat(u_blocks, hold_steps, axis=0)[:n_steps]
    x0 = plant.equilibrium(np.array([3.0, 3.0])) * (1.0 + rng.uniform(-initial_perturbation, initial_perturbation, size=4) * 0.25)
    x0 = np.maximum(x0, 1.0)
    return simulate_system(plant, x0, commands, dt, label=label or f"tank_seed_{seed}")


def generate_oscillator_trajectory(
    plant: FeedbackLinearizableOscillator | None = None,
    *,
    seed: int = 3,
    n_steps: int = 300,
    dt: float = 0.05,
    label: str = "",
) -> Trajectory:
    """Generate a safe excitation trajectory inside ``|x2| < pi/2`` for the 2D oscillator."""
    plant = FeedbackLinearizableOscillator() if plant is None else plant
    rng = np.random.default_rng(seed)
    x = rng.uniform([-0.4, -0.3], [0.4, 0.3])
    states = [x.copy()]
    commands = []
    for k in range(n_steps):
        # Gentle stabilizing reference + multisine excitation to stay strictly inside |x2| < pi/2
        r = 0.35 * np.sin(0.9 * k * dt) + 0.15 * np.cos(2.1 * k * dt)
        z = plant.encode(x)
        v_cmd = -3.0 * (z[0] - r) - 2.6 * z[1] + rng.normal(0.0, 0.35)
        u = plant.feedback_linearizing_input(x, float(v_cmd))
        sol = solve_ivp(lambda _t, y: plant.rhs(y, u), (0.0, dt), x, rtol=1e-9, atol=1e-11)
        if not sol.success:
            raise RuntimeError(sol.message)
        x = sol.y[:, -1]
        commands.append(u)
        states.append(x.copy())
    return Trajectory(np.asarray(states), np.asarray(commands), dt, label=label or f"osc_seed_{seed}")


# Convenience aliases
Tank = QuadrupleTank


def generate(seed: int = 7, n: int = 360, dt: float = 1.0) -> Trajectory:
    """Convenience alias for ``generate_tank_trajectory``."""
    return generate_tank_trajectory(seed=seed, n_steps=n, dt=dt)
