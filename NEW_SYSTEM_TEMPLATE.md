# New-System Adaptation Protocol

Copy this checklist into your project folder and complete every item **before inspecting your held-out test set**. The notebook numbers indicate where each specification plugs directly into `normalform_toolkit`.

---

## 1. Physical System & Data Contract (`00_system_and_data_contract.ipynb`)

- **System name, data provenance, license, acquisition date:**
- **State vector $x \in \mathbb{R}^n$, physical units, and observability:** *(Note: which channels are measured directly vs. estimated? If estimated, document observer error bounds and prevent test leakage.)*
- **Input vector $u \in \mathbb{R}^m$, units, actuator saturation limits $[u_{\min}, u_{\max}]$:**
- **Controlled outputs $y = h(x) \in \mathbb{R}^p$ and target reference domain:**
- **Sampling period $\Delta t$, zero-order-hold alignment, sensor/actuator delays, quantization:**
- **Train / validation / test split:** *(Prefer separate experimental runs; if splitting a single time series, declare non-empty chronological embargo lengths.)*
- **Data checksums (SHA-256) and immutable version tag:**

```python
from normalform_toolkit import Trajectory, chronological_split, fit_scaler

record = Trajectory(x=states, u=held_commands, dt=sample_period, label="my_plant")
train, val, test = chronological_split(record, train_end=..., val_start=..., val_end=..., test_start=...)
x_scaler = fit_scaler(train.x)  # Fit strictly on training states
```

---

## 2. Identification Baselines & Normal-Form Geometry (`01` & `02`)

- **Strong baselines & regularization grid** (selected on validation only):
  - Persistence, Linear Ridge, Nonlinear-Feature Ridge, and any physics-informed basis (e.g., $\sqrt{h}$, $\sin/\cos$, polynomials).
- **Normal-form decomposition** $n = r + (n - r)$:
  - Internal dimension $r$, external dimension $n - r$, vector relative degree $(r_1, \dots, r_m)$.
- **Input distribution involutivity check** (Frobenius theorem; Isidori 1995, Sec. 1.4; Course Notes Sec. 18):
  - Verify $\operatorname{rank}[G, [g_i, g_j]] = \operatorname{rank}(G)$ on the operating domain.
- **Candidate chart $T(x) = (\eta(x), \xi(x))$**:
  - Verify invertibility ($\sigma_{\min}(J_T) > 0$, $\lVert J_D J_T - I \rVert_2 < 1$), physical input annihilation $\lVert D\eta\, G_p \rVert_2$, and external gain conditioning $\sigma_{\min}(D\xi\, G_p)$.
  - Check the affine internal obstruction rank tail (`obstruction_svd_diagnostic`) before restricting internal dynamics to be affine in $\eta$.

---

## 3. Neural Normal-Form Architecture (`03_neural_normal_form_architectures.ipynb`)

- **Architecture choice:** Unconstrained `NormalFormAE` vs. exact-inverse `StructuredNormalFormNet` (`InvertibleCouplingChart` + `ContractingInternal`).
- **Training controls:** Multi-step rollout horizon, one-step vs. multi-step weight, integrator (`euler` vs. `midpoint`), learning rate, epoch budget, random seeds, early-stopping metric.
- **Contracting internal rate matrix $K \succ 0$ and residual fraction $c \in (0, 1)$:**
  - Analytic fixed-output contraction floor: $\alpha = (1 - c)\lambda_{\min}(K)$.
- **Physical transfer residual decomposition:**
  $$\Delta = D\eta(x) f_p(x) - q_\theta(\eta, \xi) + D\eta(x) G_p(x) u + D\eta(x) w.$$

---

## 4. Frozen Evaluation & Closed-Loop Trial (`04` & `05`)

- **Forecast endpoints:** 1-step, multi-step non-overlapping endpoint windows, and full-run free-running rollout (normalized strictly by `train` std).
- **Independent statistical unit** for `paired_bootstrap`: distinct plants or distinct randomized trajectories (never correlated timestamps from one run).
- **Matched controller trial:** identical plant ODE, tolerances, hold period $\Delta t$, saturation $[u_{\min}, u_{\max}]$, anti-windup rule, and gain-selection budget.
- **Coordinate invariance check:** verify that any learned internal feature actually enters $u$ before attributing closed-loop tracking differences to it.

---

## 5. Stability Verification Contract (`06_stability_verification_and_certificates.ipynb`)

- **Actual sampled closed-loop map $F_{p,r}$** (including controller memory, saturation, anti-windup).
- **Continuous parameter box & reference set** vs. finite sample grid.
- **Uniform contraction bound $\rho < 1$, physical residual $\epsilon$, and radius $R$** satisfying $\epsilon \le (1-\rho)R$ and held-interval constraint invariance.
- **Scope labeling:** Never promote finite-grid Jacobians, auto-differentiated point samples, or test-set RMSE into formal uniform stability certificates.
