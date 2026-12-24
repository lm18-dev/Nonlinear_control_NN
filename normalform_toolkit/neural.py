"""Deep learning architectures for normal-form identification and contracting internal dynamics.

Implements two contrasting inductive-bias regimes:
  1. ``NormalFormAE`` (unconstrained autoencoder prototype):
     Learns encoder ``T_theta``, decoder ``D_theta``, input-free internal drift
     ``q_theta(eta, xi)``, and input-affine external dynamics
     ``a_theta(eta, xi) + B_theta(eta, xi) u``.
     Invertibility and physical input annihilation are *not* guaranteed by
     construction and must be audited via ``sampled_structure_diagnostics``
     (including Proposition 1's derivative-cycle residual ``||J_D J_T - I||_2``).

  2. ``StructuredNormalFormNet`` (physics- and geometry-constrained architecture):
     - Exact diffeomorphism on internal coordinates via ``InvertibleCouplingChart``
       (RealNVP-style coupling layers; Dinh et al., ICLR 2017) composed with an
       output-preserving shear -> exact analytic inverse and ``det(DT) == 1``.
     - Nonaffine ``ContractingInternal`` vector field with operator-norm-bounded
       matrices -> mathematically guaranteed fixed-output contraction
       ``sym(D_eta q_theta) <= -(1 - c) lambda_min(K) I`` (Lohmiller & Slotine 1998;
       Jaffe et al., NeurIPS 2024).
     - Midpoint (RK2) latent integration to reduce discretization drift over multi-step
       horizons (Chen et al., NeurIPS 2018).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch
from torch import nn

from .data import ChannelScaler, Trajectory


def mlp(d_in: int, d_out: int, width: int = 32, depth: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(d_in, width), nn.Tanh()]
    for _ in range(depth - 1):
        layers.extend([nn.Linear(width, width), nn.Tanh()])
    layers.append(nn.Linear(width, d_out))
    return nn.Sequential(*layers)


class ResidualMap(nn.Module):
    """Identity-initialized smooth residual map ``x -> x + g_theta(x)``."""

    def __init__(self, dim: int, width: int = 32):
        super().__init__()
        self.net = mlp(dim, dim, width=width)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class InvertibleCouplingChart(nn.Module):
    """Output-anchored invertible chart with exact analytic inverse and ``det(DT) == 1``.

    Given physical states ``x = (xi, x_rest)`` (or arbitrary linear shear ``S x = (e, xi)``),
    applies alternating additive coupling layers (RealNVP-style) on the internal coordinates
    conditioned on ``xi``:
        e_1' = e_1 + s_1(e_2, xi),   e_2' = e_2
        e_2'' = e_2' + s_2(e_1', xi), e_1'' = e_1'
    Because each triangular shear has unit Jacobian determinant, the composition is a
    global C^infty diffeomorphism on R^n with exact closed-form inverse and zero
    reconstruction error by construction.
    """

    def __init__(
        self,
        base_matrix: np.ndarray,
        internal_dim: int,
        *,
        width: int = 24,
        n_blocks: int = 2,
        z_mean: np.ndarray | None = None,
        z_std: np.ndarray | None = None,
    ):
        super().__init__()
        mat = np.asarray(base_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError("base_matrix must be square")
        if not (1 <= internal_dim < len(mat)):
            raise ValueError("internal_dim must lie in [1, n-1]")
        self.n = len(mat)
        self.r = int(internal_dim)
        self.ext_dim = self.n - self.r
        self.register_buffer("base_matrix", torch.as_tensor(mat, dtype=torch.float64))
        self.register_buffer("base_inv", torch.as_tensor(np.linalg.inv(mat), dtype=torch.float64))
        zm = np.zeros(self.n, dtype=np.float64) if z_mean is None else np.asarray(z_mean, dtype=np.float64)
        zs = np.ones(self.n, dtype=np.float64) if z_std is None else np.maximum(np.asarray(z_std, dtype=np.float64), 1e-6)
        self.register_buffer("z_mean", torch.as_tensor(zm, dtype=torch.float64))
        self.register_buffer("z_std", torch.as_tensor(zs, dtype=torch.float64))

        self.shifts = nn.ModuleList()
        for _ in range(n_blocks):
            if self.r == 1:
                net = mlp(self.ext_dim, 1, width=width)
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
                self.shifts.append(net)
            else:
                half_a = self.r // 2
                half_b = self.r - half_a
                net_a = mlp(half_b + self.ext_dim, half_a, width=width)
                net_b = mlp(half_a + self.ext_dim, half_b, width=width)
                for net in (net_a, net_b):
                    nn.init.zeros_(net[-1].weight)
                    nn.init.zeros_(net[-1].bias)
                self.shifts.append(nn.ModuleList([net_a, net_b]))

    def _norm_eta_xi(self, eta: torch.Tensor, xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eta_n = (eta - self.z_mean[: self.r]) / self.z_std[: self.r]
        xi_n = (xi - self.z_mean[self.r :]) / self.z_std[self.r :]
        return eta_n, xi_n

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z0 = x @ self.base_matrix.T
        eta = z0[..., : self.r]
        xi = z0[..., self.r :]
        xi_n = (xi - self.z_mean[self.r :]) / self.z_std[self.r :]
        for block in self.shifts:
            if self.r == 1:
                eta = eta + block(xi_n)
            else:
                half_a = self.r // 2
                e_a, e_b = eta[..., :half_a], eta[..., half_a:]
                eb_n = (e_b - self.z_mean[half_a : self.r]) / self.z_std[half_a : self.r]
                e_a = e_a + block[0](torch.cat((eb_n, xi_n), dim=-1))
                ea_n = (e_a - self.z_mean[:half_a]) / self.z_std[:half_a]
                e_b = e_b + block[1](torch.cat((ea_n, xi_n), dim=-1))
                eta = torch.cat((e_a, e_b), dim=-1)
        return torch.cat((eta, xi), dim=-1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        eta = z[..., : self.r]
        xi = z[..., self.r :]
        xi_n = (xi - self.z_mean[self.r :]) / self.z_std[self.r :]
        for block in reversed(self.shifts):
            if self.r == 1:
                eta = eta - block(xi_n)
            else:
                half_a = self.r // 2
                e_a, e_b = eta[..., :half_a], eta[..., half_a:]
                ea_n = (e_a - self.z_mean[:half_a]) / self.z_std[:half_a]
                e_b = e_b - block[1](torch.cat((ea_n, xi_n), dim=-1))
                eb_n = (e_b - self.z_mean[half_a : self.r]) / self.z_std[half_a : self.r]
                e_a = e_a - block[0](torch.cat((eb_n, xi_n), dim=-1))
                eta = torch.cat((e_a, e_b), dim=-1)
        z0 = torch.cat((eta, xi), dim=-1)
        return z0 @ self.base_inv.T


class NormalFormAE(nn.Module):
    """Unconstrained autoencoder normal-form surrogate.

    Latent vector field:
        eta_dot = q_theta(eta, xi)
        xi_dot  = a_theta(eta, xi) + B_theta(eta, xi) u

    Supports explicit Euler or RK2 midpoint integration.
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        internal_dim: int,
        *,
        width: int = 32,
        integrator: str = "midpoint",
    ):
        super().__init__()
        if not (0 < internal_dim < state_dim) or input_dim < 1:
            raise ValueError("Invalid state/input/internal dimensions")
        if integrator not in ("euler", "midpoint"):
            raise ValueError("integrator must be 'euler' or 'midpoint'")
        self.n = int(state_dim)
        self.m = int(input_dim)
        self.r = int(internal_dim)
        self.integrator = integrator
        self.encoder = ResidualMap(state_dim, width)
        self.decoder = ResidualMap(state_dim, width)
        self.internal = mlp(state_dim, internal_dim, width)
        self.external = mlp(state_dim, state_dim - internal_dim, width)
        self.gain = mlp(state_dim, (state_dim - internal_dim) * input_dim, width)

    def latent_rhs(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        q = self.internal(z)
        a = self.external(z)
        b = self.gain(z).reshape(-1, self.n - self.r, self.m)
        bu = torch.bmm(b, u.unsqueeze(-1)).squeeze(-1)
        return torch.cat((q, a + bu), dim=-1)

    def latent_step(self, z: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self.latent_rhs(z, u)
        if self.integrator == "euler":
            return z + dt * k1
        z_mid = z + 0.5 * dt * k1
        k2 = self.latent_rhs(z_mid, u)
        return z + dt * k2

    def forward(self, x: torch.Tensor, u: torch.Tensor, dt: float):
        z = self.encoder(x)
        z_next = self.latent_step(z, u, dt)
        return self.decoder(z_next), self.decoder(z), z_next

    def step_numpy(
        self,
        x: np.ndarray,
        u: np.ndarray,
        dt: float,
        x_scaler: ChannelScaler,
        u_scaler: ChannelScaler,
    ) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            xn = torch.as_tensor(x_scaler.transform(x)[None, :], dtype=torch.float64)
            un = torch.as_tensor(u_scaler.transform(u)[None, :], dtype=torch.float64)
            yn, _, _ = self.forward(xn, un, dt)
        return x_scaler.inverse_transform(yn.numpy()[0])


class ContractingInternal(nn.Module):
    """Nonaffine internal vector field with mathematically guaranteed contraction.

    Parameterization:
        q(eta, xi) = -K d + c * lambda_min(K) * V_bar * [tanh(W_bar d + b(xi)) - tanh(b(xi))]
    where ``d = eta - r(xi)``, ``K > 0`` is symmetric positive definite, ``0 < c < 1``,
    and ``||V_bar||_2 < 1``, ``||W_bar||_2 < 1`` via Frobenius normalization.

    Theorem (Proposition 2.1): For any fixed external signal ``xi``,
        sym(D_eta q(eta, xi)) <= -(1 - c) * lambda_min(K) * I
    uniformly on R^r.
    """

    def __init__(
        self,
        internal_dim: int,
        external_dim: int,
        k: np.ndarray,
        *,
        width: int = 16,
        residual_fraction: float = 0.85,
        xi_mean: np.ndarray | None = None,
        xi_std: np.ndarray | None = None,
        eta_mean: np.ndarray | None = None,
    ):
        super().__init__()
        k_arr = np.asarray(k, dtype=np.float64)
        eig = np.linalg.eigvalsh(k_arr)
        if k_arr.shape != (internal_dim, internal_dim) or not np.allclose(k_arr, k_arr.T) or eig[0] <= 0.0:
            raise ValueError("K must be symmetric positive definite")
        if not (0.0 < residual_fraction < 1.0):
            raise ValueError("residual_fraction must lie strictly in (0, 1)")
        self.register_buffer("k", torch.as_tensor(k_arr, dtype=torch.float64))
        xm = np.zeros(external_dim, dtype=np.float64) if xi_mean is None else np.asarray(xi_mean, dtype=np.float64)
        xs = np.ones(external_dim, dtype=np.float64) if xi_std is None else np.maximum(np.asarray(xi_std, dtype=np.float64), 1e-6)
        em = np.zeros(internal_dim, dtype=np.float64) if eta_mean is None else np.asarray(eta_mean, dtype=np.float64)
        self.register_buffer("xi_mean", torch.as_tensor(xm, dtype=torch.float64))
        self.register_buffer("xi_std", torch.as_tensor(xs, dtype=torch.float64))
        self.register_buffer("eta_mean", torch.as_tensor(em, dtype=torch.float64))
        self.lambda_min = float(eig[0])
        self.fraction = float(residual_fraction)
        self.reference = mlp(external_dim, internal_dim, width).double()
        self.shift = mlp(external_dim, width, width).double()
        self.w = nn.Parameter(torch.randn(width, internal_dim, dtype=torch.float64) * 0.05)
        self.v = nn.Parameter(torch.zeros(internal_dim, width, dtype=torch.float64))

    @staticmethod
    def _normalized(mat: torch.Tensor) -> torch.Tensor:
        return mat / (1.0 + torch.sqrt(torch.sum(mat * mat) + 1e-8))

    def forward(self, eta: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        xi_n = (xi - self.xi_mean) / self.xi_std
        d = eta - (self.eta_mean + self.reference(xi_n))
        b = self.shift(xi_n)
        w, v = self._normalized(self.w), self._normalized(self.v)
        residual = (torch.tanh(d @ w.T + b) - torch.tanh(b)) @ v.T
        return -d @ self.k.T + self.fraction * self.lambda_min * residual

    @property
    def contraction_rate_lower_bound(self) -> float:
        return (1.0 - self.fraction) * self.lambda_min


class StructuredNormalFormNet(nn.Module):
    """Physics-informed normal-form network with exact chart inverse & contracting internals.

    Combines:
      - ``InvertibleCouplingChart`` (exact inverse, ``det DT == 1``, output-anchored)
      - ``ContractingInternal`` (guaranteed symmetric Jacobian <= -alpha I at fixed xi)
      - Smooth external drift ``a_theta(eta, xi)`` and full external input gain ``B_theta(xi)``
      - RK2 midpoint latent integration
    """

    def __init__(
        self,
        base_matrix: np.ndarray,
        internal_dim: int,
        input_dim: int,
        k_internal: np.ndarray,
        *,
        width: int = 24,
        n_coupling_blocks: int = 2,
        residual_fraction: float = 0.85,
        init_external_gain: np.ndarray | None = None,
        x_mean: np.ndarray | None = None,
        x_std: np.ndarray | None = None,
    ):
        super().__init__()
        self.n = int(len(base_matrix))
        self.r = int(internal_dim)
        self.ext_dim = self.n - self.r
        self.m = int(input_dim)
        mat = np.asarray(base_matrix, dtype=np.float64)
        if x_mean is not None and x_std is not None:
            xm = np.asarray(x_mean, dtype=np.float64)
            xs = np.asarray(x_std, dtype=np.float64)
            z_mean = mat @ xm
            z_std = np.sqrt((mat ** 2) @ (xs ** 2))
            z_std = np.maximum(z_std, 1e-6)
        else:
            z_mean = np.zeros(self.n, dtype=np.float64)
            z_std = np.ones(self.n, dtype=np.float64)
        self.register_buffer("z_mean", torch.as_tensor(z_mean, dtype=torch.float64))
        self.register_buffer("z_std", torch.as_tensor(z_std, dtype=torch.float64))

        self.chart = InvertibleCouplingChart(
            base_matrix=base_matrix,
            internal_dim=internal_dim,
            width=width,
            n_blocks=n_coupling_blocks,
            z_mean=z_mean,
            z_std=z_std,
        )
        self.internal = ContractingInternal(
            internal_dim=self.r,
            external_dim=self.ext_dim,
            k=k_internal,
            width=width,
            residual_fraction=residual_fraction,
            xi_mean=z_mean[self.r :],
            xi_std=z_std[self.r :],
            eta_mean=z_mean[: self.r],
        )
        self.external_drift = mlp(self.n, self.ext_dim, width=width)
        self.gain_residual = mlp(self.ext_dim, self.ext_dim * self.m, width=width)
        nn.init.zeros_(self.gain_residual[-1].weight)
        nn.init.zeros_(self.gain_residual[-1].bias)
        init_b = np.eye(self.ext_dim, self.m) if init_external_gain is None else np.asarray(init_external_gain, float)
        self.base_gain = nn.Parameter(torch.as_tensor(init_b, dtype=torch.float64))

    def external_gain_matrix(self, xi: torch.Tensor) -> torch.Tensor:
        xi_n = (xi - self.z_mean[self.r :]) / self.z_std[self.r :]
        delta = self.gain_residual(xi_n).reshape(-1, self.ext_dim, self.m)
        return self.base_gain.unsqueeze(0) + 0.05 * delta

    def latent_rhs(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        eta, xi = z[..., : self.r], z[..., self.r :]
        z_n = (z - self.z_mean) / self.z_std
        q = self.internal(eta, xi)
        a = self.external_drift(z_n)
        b = self.external_gain_matrix(xi)
        bu = torch.bmm(b, u.unsqueeze(-1)).squeeze(-1)
        return torch.cat((q, a + bu), dim=-1)

    def latent_step(self, z: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self.latent_rhs(z, u)
        k2 = self.latent_rhs(z + 0.5 * dt * k1, u)
        return z + dt * k2

    def forward(self, x: torch.Tensor, u: torch.Tensor, dt: float):
        z = self.chart.encode(x)
        z_next = self.latent_step(z, u, dt)
        return self.chart.decode(z_next), self.chart.decode(z), z_next

    def step_numpy(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            xt = torch.as_tensor(x[None, :], dtype=torch.float64)
            ut = torch.as_tensor(u[None, :], dtype=torch.float64)
            yt, _, _ = self.forward(xt, ut, dt)
        return yt.numpy()[0]


@dataclass
class FitHistory:
    train_loss: list[float]
    val_loss: list[float]
    train_pred_loss: list[float]
    train_rec_loss: list[float]
    selected_epoch: int


def _extract_windows(trajectories: Sequence[Trajectory], horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, us, ys = [], [], []
    for traj in trajectories:
        for start in range(0, traj.n_steps - horizon + 1):
            xs.append(traj.x[start])
            us.append(traj.u[start : start + horizon])
            ys.append(traj.x[start + 1 : start + horizon + 1])
    return np.asarray(xs, float), np.asarray(us, float), np.asarray(ys, float)


def fit_autoencoder(
    model: NormalFormAE,
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    *,
    epochs: int = 120,
    batch_size: int = 64,
    learning_rate: float = 2e-3,
    reconstruction_weight: float = 1.0,
    seed: int = 0,
) -> FitHistory:
    """Train ``NormalFormAE`` on training transitions and select the best validation checkpoint."""
    if dt <= 0.0 or epochs < 1 or batch_size < 1:
        raise ValueError("Invalid training hyperparameters")
    torch.manual_seed(seed)
    model.double()
    arrays = [tuple(torch.as_tensor(a, dtype=torch.float64) for a in part) for part in (train, val)]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=learning_rate * 0.1)
    rng = np.random.default_rng(seed)

    tr_hist, va_hist, pred_hist, rec_hist = [], [], [], []
    best, best_epoch, best_state = float("inf"), -1, None

    def _eval_losses(part):
        x, u, y = part
        yhat, xrec, _ = model(x, u, dt)
        l_pred = ((yhat - y) ** 2).mean()
        l_rec = ((xrec - x) ** 2).mean()
        return l_pred + reconstruction_weight * l_rec, l_pred, l_rec

    for epoch in range(epochs):
        order = rng.permutation(len(arrays[0][0]))
        model.train()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            optimizer.zero_grad()
            total, _, _ = _eval_losses(tuple(a[idx] for a in arrays[0]))
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_tot, tr_pred, tr_rec = _eval_losses(arrays[0])
            va_tot, _, _ = _eval_losses(arrays[1])
        tr_hist.append(float(tr_tot))
        va_hist.append(float(va_tot))
        pred_hist.append(float(tr_pred))
        rec_hist.append(float(tr_rec))
        if float(va_tot) < best:
            best, best_epoch = float(va_tot), epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return FitHistory(tr_hist, va_hist, pred_hist, rec_hist, best_epoch)


def fit_structured_normal_form(
    model: StructuredNormalFormNet,
    train_trajs: Sequence[Trajectory],
    val_trajs: Sequence[Trajectory],
    state_scale: np.ndarray,
    *,
    horizon: int = 5,
    epochs: int = 120,
    batch_size: int = 64,
    learning_rate: float = 3e-3,
    one_step_weight: float = 0.25,
    seed: int = 0,
) -> FitHistory:
    """Train ``StructuredNormalFormNet`` with combined one-step + multi-step rollout MSE.

    Training with a multi-step horizon directly penalizes latent drift accumulation,
    while exact chart invertibility keeps reconstruction error identically zero.
    """
    torch.manual_seed(seed)
    model.double()
    dt = train_trajs[0].dt
    tr_x0, tr_u, tr_y = _extract_windows(train_trajs, horizon)
    va_x0, va_u, va_y = _extract_windows(val_trajs, horizon)
    scale_t = torch.as_tensor(state_scale, dtype=torch.float64)

    tr_t = tuple(torch.as_tensor(a, dtype=torch.float64) for a in (tr_x0, tr_u, tr_y))
    va_t = tuple(torch.as_tensor(a, dtype=torch.float64) for a in (va_x0, va_u, va_y))

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=learning_rate * 0.1)
    rng = np.random.default_rng(seed)

    def _window_loss(batch):
        x0, u_seq, y_seq = batch
        z = model.chart.encode(x0)
        preds = []
        for t in range(u_seq.shape[1]):
            z = model.latent_step(z, u_seq[:, t, :], dt)
            preds.append(model.chart.decode(z))
        pred_seq = torch.stack(preds, dim=1)
        err = (pred_seq - y_seq) / scale_t
        l1 = (err[:, 0, :] ** 2).mean()
        lm = (err ** 2).mean()
        return one_step_weight * l1 + (1.0 - one_step_weight) * lm, l1, lm

    tr_hist, va_hist, l1_hist, lm_hist = [], [], [], []
    best, best_epoch, best_state = float("inf"), -1, None

    for epoch in range(epochs):
        order = rng.permutation(len(tr_t[0]))
        model.train()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            optimizer.zero_grad()
            loss, _, _ = _window_loss(tuple(a[idx] for a in tr_t))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_l, tr_1, tr_m = _window_loss(tr_t)
            va_l, _, _ = _window_loss(va_t)
        tr_hist.append(float(tr_l))
        va_hist.append(float(va_l))
        l1_hist.append(float(tr_1))
        lm_hist.append(float(tr_m))
        if float(va_l) < best:
            best, best_epoch = float(va_l), epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return FitHistory(tr_hist, va_hist, l1_hist, lm_hist, best_epoch)


def fit_internal_law(
    law: ContractingInternal,
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    epochs: int = 100,
    learning_rate: float = 2e-3,
    batch_size: int = 64,
    seed: int = 0,
) -> FitHistory:
    """Fit ``ContractingInternal`` directly to ``(eta, xi, q_target)`` derivative tuples."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0.0:
        raise ValueError("Invalid fit hyperparameters")
    torch.manual_seed(seed)
    law.double()
    parts = [tuple(torch.as_tensor(a, dtype=torch.float64) for a in data) for data in (train, val)]
    optimizer = torch.optim.Adam(law.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)

    tr_hist, va_hist = [], []
    best, selected, best_state = float("inf"), -1, None

    def _loss(data):
        eta, xi, target = data
        return ((law(eta, xi) - target) ** 2).mean()

    for epoch in range(epochs):
        order = rng.permutation(len(parts[0][0]))
        law.train()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            optimizer.zero_grad()
            l = _loss(tuple(a[idx] for a in parts[0]))
            l.backward()
            optimizer.step()
        law.eval()
        with torch.no_grad():
            tr, va = float(_loss(parts[0])), float(_loss(parts[1]))
        tr_hist.append(tr)
        va_hist.append(va)
        if va < best:
            best, selected = va, epoch
            best_state = {k: v.detach().clone() for k, v in law.state_dict().items()}

    assert best_state is not None
    law.load_state_dict(best_state)
    return FitHistory(tr_hist, va_hist, tr_hist, [0.0] * len(tr_hist), selected)


def sampled_structure_diagnostics(
    model: NormalFormAE | StructuredNormalFormNet,
    states: np.ndarray,
    physical_gain: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Audit encoder diffeomorphism, Proposition 1 cycle residual, external gain, and internal spectrum.

    Computes at each supplied state ``x``:
      - ``min_encoder_singular_value``: ``min_x sigma_min(J_T(x))``
      - ``max_cycle_jacobian_residual``: ``max_x ||J_D(T(x)) J_T(x) - I||_2`` (Proposition 1)
      - ``max_reconstruction_error``: ``max_x ||D(T(x)) - x||_2``
      - ``min_external_gain_singular_value``: ``min_x sigma_min(B(z))``
      - ``max_internal_symmetric_eigenvalue``: ``max_x lambda_max(sym(D_eta q(eta, xi)))``
      - ``max_physical_input_annihilation_error`` (if ``physical_gain`` is supplied):
        ``max_x ||D_x eta(x) G_phys||_2``

    Note: Finite-state diagnostics never replace domain-wide uniform enclosures.
    """
    x = np.atleast_2d(np.asarray(states, dtype=torch.float64 if False else np.float64))
    if x.shape[1] != model.n or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite state rows matching model.n")
    model.eval()
    g_t = None if physical_gain is None else torch.as_tensor(physical_gain, dtype=torch.float64)
    eye = torch.eye(model.n, dtype=torch.float64)

    enc_fn = model.chart.encode if isinstance(model, StructuredNormalFormNet) else model.encoder
    dec_fn = model.chart.decode if isinstance(model, StructuredNormalFormNet) else model.decoder

    sv_enc, cycle_res, rec_err, sv_gain, traces, sym_eigs, g_ann = [], [], [], [], [], [], []

    for row in x:
        pt = torch.as_tensor(row, dtype=torch.float64)
        jt = torch.autograd.functional.jacobian(enc_fn, pt)
        z = enc_fn(pt)
        jd = torch.autograd.functional.jacobian(dec_fn, z)
        rec = dec_fn(z)

        if isinstance(model, StructuredNormalFormNet):
            b = model.external_gain_matrix(z[model.r :].unsqueeze(0))[0]
            eta = z[: model.r].detach().requires_grad_(True)
            xi = z[model.r :].detach()
            jq = torch.autograd.functional.jacobian(lambda e: model.internal(e.unsqueeze(0), xi.unsqueeze(0))[0], eta)
        else:
            b = model.gain(z).reshape(model.n - model.r, model.m)
            eta = z[: model.r].detach().requires_grad_(True)
            xi = z[model.r :].detach()
            jq = torch.autograd.functional.jacobian(lambda e: model.internal(torch.cat((e, xi))), eta)

        sym = 0.5 * (jq + jq.T)
        sv_enc.append(float(torch.linalg.svdvals(jt)[-1]))
        cycle_res.append(float(torch.linalg.norm(jd @ jt - eye, ord=2)))
        rec_err.append(float(torch.linalg.vector_norm(rec - pt).detach()))
        sv_gain.append(float(torch.linalg.svdvals(b)[-1].detach()))
        traces.append(float(torch.trace(jq)))
        sym_eigs.append(float(torch.linalg.eigvalsh(sym)[-1]))
        if g_t is not None:
            g_ann.append(float(torch.linalg.norm(jt[: model.r, :] @ g_t, ord=2)))

    out: dict[str, float | int] = {
        "min_encoder_singular_value": min(sv_enc),
        "max_cycle_jacobian_residual": max(cycle_res),
        "max_reconstruction_error": max(rec_err),
        "min_external_gain_singular_value": min(sv_gain),
        "max_internal_trace": max(traces),
        "max_internal_symmetric_eigenvalue": max(sym_eigs),
        "sample_count": int(len(x)),
    }
    if g_ann:
        out["max_physical_input_annihilation_error"] = max(g_ann)
    return out
