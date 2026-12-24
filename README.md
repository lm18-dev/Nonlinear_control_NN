# Verified Nonlinear Normal Forms: Theory & Deep-Learning Control Toolbox

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Bridging Differential-Geometric Nonlinear Control and Physics-Informed Deep Learning.**
> A self-contained theoretical monograph, a portable Python package (`normalform_toolkit`), and eight executable notebooks for learning, auditing, and conditionally verifying nonlinear normal-form representations.

---

## Core Scientific Question

Feedback linearization transforms an input-affine nonlinear plant $\dot{x} = f_p(x) + G_p(x)u,\ y = h(x)$ through a local diffeomorphism $z = T(x) = (\eta, \xi)$ into a cascade of **input-free internal dynamics** and **input-affine external dynamics**:

$$\dot{\eta} = q(\eta, \xi), \qquad \dot{\xi} = a(\eta, \xi) + B(\eta, \xi)\,u.$$

When $T$ is hard to construct analytically, a neural autoencoder or invertible flow can be trained to approximate $T_\theta$ and $(q_\theta, a_\theta, B_\theta)$ jointly from data. **However, imposing an input-free latent block inside a neural network does *not* by itself guarantee a physical normal form, forecast superiority, or closed-loop stability.**

This repository cleanly separates — theoretically and computationally — three questions that are routinely conflated in data-driven control:

1. **Geometric Realizability:** Is $T_\theta$ a genuine diffeomorphism on the operating domain? Does the input distribution satisfy Frobenius involutivity, and does the chart actually annihilate the physical input field ($D\eta(x)G_p(x) = 0$)?
2. **Predictive Generalization:** Does the structured neural model beat strong, leak-free baselines (persistence, linear ridge, nonlinear-feature ridge, physics-basis ridge) across multi-step horizons and independent test scenarios?
3. **Physical Closed-Loop Stability:** Under zero-order-hold actuation, actuator saturation, anti-windup, and model mismatch $\Delta$, what exact regional stability tube can be certified for the *actual physical plant*?

---

## Repository Map

```text
verified-nonlinear-normal-forms/
├── README.md                              # Project overview, theory highlights, quickstart & evidence
├── NEW_SYSTEM_TEMPLATE.md                 # Fill-in protocol for adapting the toolbox to a new plant
├── pyproject.toml                         # Editable package installation (normalform_toolkit)
├── docs/
│   └── THEORY.md                          # Complete GitHub-rendered theory guide & bibliography
├── dissertation/
│   ├── verified_nonlinear_normal_forms.tex  # LaTeX monograph source (with proofs)
│   └── verified_nonlinear_normal_forms.pdf  # Compiled monograph PDF
├── normalform_toolkit/                    # Core Python library
│   ├── systems.py                         # NonlinearSystem protocol, QuadrupleTank & 2D Oscillator
│   ├── data.py                            # Trajectory contract, chronological embargo splits, train-only scalers
│   ├── baselines.py                       # Persistence, Linear, Nonlinear & Sqrt Ridge comparators
│   ├── geometry.py                        # LinearChart, Lie brackets, Frobenius involutivity, SVD obstruction
│   ├── neural.py                          # NormalFormAE, InvertibleCouplingChart, ContractingInternal, StructuredNormalFormNet
│   ├── metrics.py                         # Multi-horizon NRMSE, open-loop rollouts, paired scenario bootstrap
│   ├── control.py                         # Sample-and-hold PI & Feedback-Linearization PI with anti-windup
│   ├── verification.py                    # Sampled Jacobians, discrete Lyapunov, residual tube, conjugacy, tank potential
│   └── plotting.py                        # Shared Matplotlib figure styling
├── notebooks/                             # Eight executable notebooks covering theory, ID, control, and verification
│   ├── 00_system_and_data_contract.ipynb
│   ├── 01_identification_baselines.ipynb
│   ├── 02_normal_form_geometry_and_obstruction.ipynb
│   ├── 03_neural_normal_form_architectures.ipynb
│   ├── 04_multistep_evaluation_and_statistics.ipynb
│   ├── 05_closed_loop_control_comparison.ipynb
│   ├── 06_stability_verification_and_certificates.ipynb
│   └── 07_historical_evidence_and_portability_guide.ipynb
├── examples/
│   └── reported_results.json              # Machine-readable summary of measured and synthetic benchmark results
├── scripts/
│   ├── build_notebooks.py                 # Reproducible notebook source generator
│   └── check_notebooks.py                 # Headless validation runner
└── tests/
    └── test_toolkit.py                    # Unit tests for all mathematical & API contracts
```

---

## Theoretical Highlights

Read the complete derivations in **[`docs/THEORY.md`](docs/THEORY.md)** or the compiled **[`dissertation/verified_nonlinear_normal_forms.pdf`](dissertation/verified_nonlinear_normal_forms.pdf)**. The theoretical development builds directly on **Prof. Andrea Bisoffi's** *Nonlinear Control Systems* lecture notes (Politecnico di Milano) alongside foundational control and deep-learning references (Isidori 1995; Khalil 2002; Sastry 1999; Slotine & Li 1991; Lohmiller & Slotine 1998; Goodfellow et al. 2016; Dinh et al. 2017; Chen et al. 2018; Jaffe et al. 2024):

| Result | Mathematical Statement | Key Insight |
| :--- | :--- | :--- |
| **Prop. 1 (Autoencoder Diffeomorphism)** | $\lVert J_D(T(x))J_T(x) - I\rVert_2 \le \varepsilon < 1 \implies \sigma_{\min}(J_T(x)) \ge \frac{1-\varepsilon}{\lVert J_D(T(x))\rVert_2} > 0$ | Pointwise reconstruction loss alone does not prove invertibility; derivative-cycle bounds or exact coupling layers ($\det DT \equiv 1$) do. |
| **Prop. 2 (Contracting Nonaffine Internals)** | $q_\theta = -Kd + c\lambda_{\min}(K)\bar{V}[\tanh(\bar{W}d + b(\xi)) - \tanh(b(\xi))]$ with $\lVert\bar{V}\rVert_2, \lVert\bar{W}\rVert_2 < 1 \implies \operatorname{sym}(D_\eta q_\theta) \preceq -(1-c)\lambda_{\min}(K)I$ | Removes the affine restriction while preserving a closed-form global contraction rate $\alpha = (1-c)\lambda_{\min}(K)$ and continuous error tube $\epsilon/\alpha$. |
| **Thm. 3 (Affine Internal Obstruction)** | For Johansson's four-tank plant with $\xi=(h_1,h_2)$ and $D\eta G = 0$, **no** $C^1$ local diffeomorphism $T=(\eta, \xi)$ makes $\dot\eta = A(\xi)\eta + b(\xi)$ exact on any open positive-height set. | Proved via input-invariance reduction ($\eta = \psi(e)$), translated-square-root Wronskian/Vandermonde independence, and $\dim(\text{Aff}(\mathbb{R}^2)) = 6 < 7$, yielding an Eckart–Young rank-6 lower bound. |
| **Thm. 4 (Sampled Residual-Tube Stability)** | If $d_{p,r}(F_{p,r}(X), X^*) \le \rho\,d_{p,r}(X, X^*) + \epsilon$ uniformly with $\epsilon \le (1-\rho)R$ and held-interval safety, the $R$-sublevel is invariant with ultimate tube $\epsilon/(1-\rho)$. | Separates finite Jacobian diagnostics from true regional certificates; by **Coordinate Conjugacy** ($P_z = S^{-T}PS^{-1}$), an invertible chart alone leaves the physical region unchanged unless it enters the controller or simplifies a restricted proof class. |

---

## Interactive Notebook Toolbox

The toolbox is organized into eight sequential notebooks combining mathematical derivations, executable code, structural diagnostics, and figures. Each notebook isolates the plant and dataset definition in a single configuration block so the workflow can be adapted directly to new nonlinear systems.

| # | Notebook | Nonlinear Control & Deep Learning Concepts | Visuals & Deliverables |
| :-: | :--- | :--- | :--- |
| **00** | [`00_system_and_data_contract.ipynb`](notebooks/00_system_and_data_contract.ipynb) | Input-affine ZOH contracts, chronological splits with embargoes, quantifying random-split temporal leakage | State/input trajectories, embargo timeline, random vs. chronological leakage comparison |
| **01** | [`01_identification_baselines.ipynb`](notebooks/01_identification_baselines.ipynb) | Persistence, Linear Ridge, Nonlinear-Feature Ridge, Physics-Matched $\sqrt{h}$ Ridge; bias–variance & validation selection | Regularization curves, 1-step vs. 10-step NRMSE bar charts, channel residuals |
| **02** | [`02_normal_form_geometry_and_obstruction.ipynb`](notebooks/02_normal_form_geometry_and_obstruction.ipynb) | Lie derivatives, Frobenius involutivity (positive & negative witnesses), minimum vs. nonminimum phase zero dynamics, physical Lyapunov potential $V(H;H^*)$, **Theorem 3 SVD rank-6 obstruction** | Phase portraits (min- vs. nonmin-phase), $V(H;H^*)$ sublevel contours, Eckart–Young singular-value spectrum |
| **03** | [`03_neural_normal_form_architectures.ipynb`](notebooks/03_neural_normal_form_architectures.ipynb) | Unconstrained `NormalFormAE` vs. exact-inverse `StructuredNormalFormNet` (RealNVP coupling + `ContractingInternal` + RK2 midpoint), Proposition 1 cycle-Jacobian audit | Train/val loss curves, structural audit table, latent contraction convergence curves |
| **04** | [`04_multistep_evaluation_and_statistics.ipynb`](notebooks/04_multistep_evaluation_and_statistics.ipynb) | Multi-horizon endpoint rollouts (1, 5, 10 steps) vs. free-running simulation across **independent test trajectories**; paired scenario bootstrap 95% CIs | Horizon error-growth curves, free-running trajectories, bootstrap CI forest plot |
| **05** | [`05_closed_loop_control_comparison.ipynb`](notebooks/05_closed_loop_control_comparison.ipynb) | Matched 2 s ZOH closed-loop trials on nominal & parameter-shifted plants: Direct PI, Feedback-Linearization PI (affine vs. neural), and chart-dependent internal feedback | Step-tracking responses, pump saturation & anti-windup logs, shifted-plant robustness bars |
| **06** | [`06_stability_verification_and_certificates.ipynb`](notebooks/06_stability_verification_and_certificates.ipynb) | Exact sampled closed-loop Jacobians (with integrator state), discrete Lyapunov solution, **coordinate conjugacy ($P_z = S^{-T}PS^{-1}$)**, residual tube $\epsilon/(1-\rho)$ | Eigenvalue unit-circle plot, conjugate Lyapunov ellipsoids, residual-tube invariance region |
| **07** | [`07_historical_evidence_and_portability_guide.ipynb`](notebooks/07_historical_evidence_and_portability_guide.ipynb) | Empirical benchmark synthesis (DaISy power plant, InTaSet 2025, KUKA KR300, synthetic four-tank studies) + **portability example** on Prof. Bisoffi's Lecture Notes Sec. 19.2 nonlinear oscillator ($\dot x_1 = a\sin x_2,\ \dot x_2 = -x_1^2 + u$) | Benchmark summary plots + end-to-end 2D oscillator identification and feedback-linearization tracking |

---

## Experimental Evidence Summary

The table below reports both positive and negative outcomes across measured physical datasets and controlled simulation studies (machine-readable summary in [`examples/reported_results.json`](examples/reported_results.json)):

| ID | Benchmark Study | Primary Quantitative Result | Key Conclusion |
| :-: | :--- | :--- | :--- |
| **E1** | **DaISy Power-Plant Audit** | Leading column is a sequential sample index rather than an input; under chronological embargo splits, ridge ARX lost to persistence on 2/3 channels. | Physical schemas, units, and temporal embargoes must be audited before fitting neural state-space models. |
| **E2** | **InTaSet 2025 Measured Four-Tank** | 20 s NRMSE: unconstrained `NormalFormAE` **0.5062** vs. Linear Ridge **0.2116** (300 s: 1.5096 vs. 0.8028); latent gain/trace targets failed. | Unconstrained autoencoder surrogates struggle on scarce noisy physical records without strong inductive bias. |
| **E3** | **KUKA KR300 Measured Robot** | 10-step NRMSE: Structured Neural **0.1237** vs. Nonlinear Ridge **0.1260** (−1.83%); Full-run: **0.8728** vs. **0.8451** (+3.28%). | Short-horizon neural gains do not automatically translate to long-horizon open-loop stability. |
| **E4** | **Synthetic Midpoint Invertible Normal Form** | 24 fresh nominal tank trajectories: 10-step full-state scaled MSE **0.000582** vs. Affine **0.000862** (17.8% RMSE gain, 95% CI: 3.7%–26.8%). | Exact invertible coupling + midpoint integration beat linear baselines nominally; physics-matched $\sqrt{h}$ ridge still leads. |
| **E5** | **Physical Sampled PI Certificate** | Uniform numerical local $P$-radius **$2.218 \times 10^{-4}$** ($\le 0.01075$ mm height shift); analytical & learned charts inherit the exact same region by conjugacy. | Contraction/remainder bounds (91.4× below domain limit) dominate local sampled-loop certificates; charts alone cannot enlarge unrestricted proofs. |
| **E6** | **Matched Internal-Feedback Trial** | 63 fresh feasible shifted plants: Frozen PI **0.2296 cm**, Analytical FB **0.2416 cm**, Learned FB **0.2415 cm** (learned vs. analytical +0.031%, 95% CI: −0.28% to +0.41%). | Predeclared 5% learned-chart advantage gate failed; internal feedback must be justified against matched analytical baselines. |

---

## Quickstart & Portability

### 1. Install Locally

```bash
git clone <your-repo-url>
cd verified-nonlinear-normal-forms
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
python -m pip install -e ".[notebooks,dev]"
```

### 2. Verify Contracts & Run Tests

```bash
python -m unittest discover -s tests -v
python scripts/check_notebooks.py
```

### 3. Adapt to Your Own Nonlinear System

Fill out [`NEW_SYSTEM_TEMPLATE.md`](NEW_SYSTEM_TEMPLATE.md) before touching your test set, then plug your measured or simulated trajectories directly into `normalform_toolkit`:

```python
import numpy as np
from normalform_toolkit import (
    Trajectory, chronological_split, fit_scaler, make_transitions,
    select_ridge_model, StructuredNormalFormNet, fit_structured_normal_form,
    sampled_structure_diagnostics,
)

# 1. Wrap your aligned state (N+1, n_x) and held input (N, n_u) arrays
traj = Trajectory(x=states, u=held_commands, dt=sample_period, label="my_plant")
train, val, test = chronological_split(traj, train_end=200, val_start=216, val_end=280, test_start=296)
scaler = fit_scaler(train.x)

# 2. Establish leak-free baselines first
ridge_lin, alpha, val_nrmse = select_ridge_model(
    make_transitions([train]), make_transitions([val]), scaler.std, mode="linear"
)

# 3. Train a geometry-constrained normal-form model with exact inverse & contracting internals
model = StructuredNormalFormNet(
    base_matrix=my_chart_matrix,
    internal_dim=r,
    input_dim=m,
    k_internal=np.eye(r) * 0.05,
)
history = fit_structured_normal_form(model, [train], [val], scaler.std, horizon=5, epochs=100)
audit = sampled_structure_diagnostics(model, test.x[::10], physical_gain=my_G_matrix)
```

### 4. Recompile the LaTeX Monograph

```bash
cd dissertation
pdflatex -halt-on-error verified_nonlinear_normal_forms.tex
pdflatex -halt-on-error verified_nonlinear_normal_forms.tex
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you use the theoretical framework or portable toolkit in academic work, please cite:

```bibtex
@misc{montiglio2026normalform,
  author = {Luca Montiglio},
  title  = {Verified Nonlinear Normal Forms: Theory, Contracting Neural Architectures, and an Auditable Control Toolbox},
  year   = {2026},
  note   = {Politecnico di Milano, Mathematical Engineering}
}
```
