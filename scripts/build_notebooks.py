"""Generate the eight executable notebooks from Python cell definitions.

Run:
    python scripts/build_notebooks.py

Each notebook pairs nonlinear-control and deep-learning theory (citing Prof.
Andrea Bisoffi's Politecnico di Milano course notes and foundational textbooks)
with executable code and isolates the plant/dataset specification in a single
configuration block for adaptation to new systems.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)


def write_nb(filename: str, cells: list[tuple[str, str]]) -> None:
    nb_cells = [
        nbf.v4.new_markdown_cell(body.strip()) if kind == "md" else nbf.v4.new_code_cell(body.strip())
        for kind, body in cells
    ]
    nb = nbf.v4.new_notebook(cells=nb_cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nbf.write(nb, OUT / filename)


SETUP_CELL = (
    "code",
    """
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add repository root to sys.path regardless of working directory
root = Path.cwd().resolve()
if root.name == "notebooks":
    root = root.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from normalform_toolkit.plotting import PALETTE, set_notebook_style
set_notebook_style()
""",
)

# =============================================================================
# 00 - System Definition, Data Contracts & Temporal Leakage Audit
# =============================================================================
write_nb(
    "00_system_and_data_contract.ipynb",
    [
        (
            "md",
            """
# 00 — System Definition, Data Contracts & Preventing Temporal Leakage

### Objectives
1. Define a fully observed, zero-order-hold (ZOH) input-affine nonlinear system $\\dot{x} = f_p(x) + G_p(x)u,\\; y = h(x)$ using the portable `Trajectory` contract.
2. Separate **chronological partitions with embargo gaps** from naive random transition splits, and quantify why random splitting leaks future dynamics across adjacent time steps *(Goodfellow et al., 2016, Ch. 5; Lesson from DaISy Power-Plant Audit E1)*.
3. Fit per-channel normalization strictly on the training partition.

### Adapting to Your Own Plant
Replace **only** the configuration cell below (`plant = ...`, `record = ...`) with your own measured or simulated arrays:
```python
record = Trajectory(x=states_Nx_plus_1, u=held_commands_N, dt=sample_period, label="my_plant")
```
Remember: `x[k]` is the state at $t_k$, and `u[k]` is held constant over $[t_k, t_{k+1})$. If only partial outputs $y$ are measured, you must first specify a state estimator and document its error bounds before applying this workflow.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
# --- SWAP THIS BLOCK FOR YOUR OWN SYSTEM ---
from normalform_toolkit import (
    QuadrupleTank,
    Trajectory,
    chronological_split,
    fit_scaler,
    generate_tank_trajectory,
    make_transitions,
)

plant = QuadrupleTank()  # Johansson (2000) minimum-phase default (gamma1=0.70, gamma2=0.60)
record = generate_tank_trajectory(plant, seed=7, n_steps=420, dt=1.0, hold_steps=12)
# -------------------------------------------

train, val, test = chronological_split(
    record,
    train_end=240,
    val_start=256,   # 16-second embargo gap
    val_end=330,
    test_start=346,  # 16-second embargo gap
)
x_scaler = fit_scaler(train.x)

print(f"Plant: {type(plant).__name__} | phase margin (gamma1 + gamma2 - 1) = {plant.phase_margin:+.2f}")
print(f"States ({plant.state_units}): {plant.state_names} | Inputs ({plant.input_units}): {plant.input_names}")
print(f"Split sizes (steps): train={train.n_steps}, val={val.n_steps}, test={test.n_steps}")
print(f"Train-only channel mean: {np.round(x_scaler.mean, 3)}")
print(f"Train-only channel std : {np.round(x_scaler.std, 3)}")
""",
        ),
        (
            "md",
            """
### Visual Audit: State/Input Trajectories and Embargo Partitions
Inspecting raw trajectories before training catches sensor saturation, unmodeled transients, and non-physical values (such as negative tank heights or misplaced index columns, as observed in the DaISy power-plant benchmark E1).
""",
        ),
        (
            "code",
            """
fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True)

# Top panel: four tank heights with chronological partition shading
t = record.time
colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"], PALETTE["crimson"]]
for idx, (name, col) in enumerate(zip(plant.state_names, colors)):
    axes[0].plot(t, record.x[:, idx], label=f"{name} ({'output' if idx < 2 else 'internal'})", color=col)

axes[0].axvspan(0, 240, color="#DBEAFE", alpha=0.35, label="Train [0, 240]")
axes[0].axvspan(240, 256, color="#FEE2E2", alpha=0.55, label="Embargo")
axes[0].axvspan(256, 330, color="#FEF3C7", alpha=0.35, label="Validation [256, 330]")
axes[0].axvspan(330, 346, color="#FEE2E2", alpha=0.55)
axes[0].axvspan(346, 420, color="#D1FAE5", alpha=0.35, label="Test [346, 420]")
axes[0].set_ylabel(f"Height ({plant.state_units})")
axes[0].set_title("Quadruple-Tank Identification Record with Leak-Free Chronological Embargo Splits")
axes[0].legend(ncol=4, loc="upper right", fontsize=8.2)

# Bottom panel: zero-order-hold pump voltages
t_u = np.arange(record.n_steps) * record.dt
axes[1].step(t_u, record.u[:, 0], where="post", label="v1 (pump 1)", color=PALETTE["navy"])
axes[1].step(t_u, record.u[:, 1], where="post", label="v2 (pump 2)", color=PALETTE["teal"])
axes[1].axhline(plant.u_min[0], ls=":", color=PALETTE["slate"], lw=1.1, label="Actuator limits [1.5, 4.5] V")
axes[1].axhline(plant.u_max[0], ls=":", color=PALETTE["slate"], lw=1.1)
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel(f"Voltage ({plant.input_units})")
axes[1].legend(ncol=3, loc="upper right", fontsize=8.5)

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Why Naive Random Splitting Leaks (Quantitative Demonstration)
Because physical states are strongly autocorrelated across adjacent samples, randomly shuffling transitions $(x_k, u_k, x_{k+1})$ places $x_{k-1}$ and $x_{k+1}$ in the training set while evaluating on $x_k$! Below we fit the *exact same* high-capacity nonlinear ridge model under a naive random split vs. our embargoed chronological split and compare apparent test error.
""",
        ),
        (
            "code",
            """
from normalform_toolkit import RidgeDynamics, normalized_rmse

x_all, u_all, y_all = make_transitions([record])
rng = np.random.default_rng(42)
perm = rng.permutation(len(x_all))
n_tr = train.n_steps
rand_tr = (x_all[perm[:n_tr]], u_all[perm[:n_tr]], y_all[perm[:n_tr]])
rand_te = (x_all[perm[-test.n_steps:]], u_all[perm[-test.n_steps:]], y_all[perm[-test.n_steps:]])

# Compare identical nonlinear ridge (weak regularization) on random vs. chronological splits
m_rand = RidgeDynamics(mode="nonlinear", alpha=1e-6).fit(*rand_tr)
m_chron = RidgeDynamics(mode="nonlinear", alpha=1e-6).fit(*make_transitions([train]))

te_chron = make_transitions([test])
nrmse_rand = normalized_rmse(m_rand.predict_batch(rand_te[0], rand_te[1]), rand_te[2], x_scaler.std)
nrmse_chron = normalized_rmse(m_chron.predict_batch(te_chron[0], te_chron[1]), te_chron[2], x_scaler.std)

print(f"Naive random-split 1-step NRMSE (LEAKY)   : {nrmse_rand:.6f}")
print(f"Chronological embargo 1-step NRMSE (HONEST): {nrmse_chron:.6f}")
print(f"Apparent optimism ratio (honest / leaky)  : {nrmse_chron / nrmse_rand:.2f}x")
""",
        ),
        (
            "md",
            """
### Key Takeaway
- **Always validate data contracts first:** `Trajectory` rejects nonfinite values, non-positive `dt`, and misaligned `(x, u)` lengths.
- **Chronological embargoes or independent trajectories are mandatory:** random transition splits artificially deflate test error by interpolating between adjacent timestamps.
""",
        ),
    ],
)

# =============================================================================
# 01 - Strong Identification Baselines (Persistence, Linear, Nonlinear & Sqrt Ridge)
# =============================================================================
write_nb(
    "01_identification_baselines.ipynb",
    [
        (
            "md",
            """
# 01 — Strong Identification Baselines Before Deep Learning

### Why Start with Baselines?
A recurring lesson in scientific machine learning *(Goodfellow et al., 2016; benchmarks E1–E4)* is that neural architectures should **never** be evaluated in isolation. Before introducing autoencoders or neural ODEs, we lock in four transparent comparators on identical training/validation splits:

1. **Persistence:** $x_{k+1} = x_k$ (sanity floor).
2. **Linear Affine Ridge:** $x_{k+1} = x_k + W [1, x_k, u_k]^T$.
3. **Generic Nonlinear-Feature Ridge:** adds $x_k^2, \\sin(x_k), \\cos(x_k), x_k \\otimes u_k$.
4. **Physics-Matched $\\sqrt{h}$ Ridge:** adds Torricelli gravity-flow features $\\sqrt{\\max(x_k, 0)}$ — a strong domain-matched upper benchmark (with *no* architectural phase guarantee).

All regularization weights $\\alpha$ are chosen strictly on **validation** data; the held-out test trajectories remain untouched until selection is frozen.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
from normalform_toolkit import (
    PersistenceDynamics,
    QuadrupleTank,
    RidgeDynamics,
    evaluate_horizons,
    fit_scaler,
    generate_tank_trajectory,
    make_transitions,
    normalized_rmse,
    select_ridge_model,
)

# Generate independent train, validation, and test trajectories (gold standard: zero temporal leakage)
plant = QuadrupleTank()
train_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=180, dt=1.0) for s in range(1, 7)]
val_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=180, dt=1.0) for s in range(101, 104)]
test_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=180, dt=1.0) for s in range(201, 207)]

tr_data = make_transitions(train_trajs)
va_data = make_transitions(val_trajs)
x_scaler = fit_scaler(tr_data[0])

alphas = (1e-7, 1e-5, 1e-3, 1e-1, 1.0, 10.0)
val_curves = {}
selected = {"Persistence": PersistenceDynamics()}

for label, mode in [("Linear Ridge", "linear"), ("Nonlinear Ridge", "nonlinear"), ("Sqrt-Physics Ridge", "sqrt")]:
    scores = []
    for alpha in alphas:
        cand = RidgeDynamics(mode=mode, alpha=alpha).fit(*tr_data)
        pred = cand.predict_batch(va_data[0], va_data[1])
        scores.append(normalized_rmse(pred, va_data[2], x_scaler.std))
    val_curves[label] = scores
    model, best_alpha, best_val = select_ridge_model(tr_data, va_data, x_scaler.std, mode=mode, alphas=alphas)
    selected[label] = model
    print(f"{label:20s} | best alpha = {best_alpha:8.1e} | val 1-step NRMSE = {best_val:.6f}")
""",
        ),
        (
            "md",
            """
### Frozen Evaluation Across 1-Step, 5-Step, 10-Step, and Full-Run Horizons
One-step prediction can look artificially accurate even when multi-step rollouts diverge. Evaluating on independent held-out test trajectories exposes error accumulation clearly.
""",
        ),
        (
            "code",
            """
summary = {}
print(f"{'Model':20s} | {'1-step':>10s} | {'5-step':>10s} | {'10-step':>10s} | {'Full-run':>10s}")
print("-" * 72)
for name, model in selected.items():
    ev = evaluate_horizons(model.step, test_trajs, x_scaler.std, horizons=(1, 5, 10))
    summary[name] = ev
    print(
        f"{name:20s} | {ev['1_step_pooled_nrmse']:10.5f} | {ev['5_step_pooled_nrmse']:10.5f} | "
        f"{ev['10_step_pooled_nrmse']:10.5f} | {ev['full_run_pooled_nrmse']:10.5f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

# Left: validation regularization curves (bias-variance tradeoff)
for (label, scores), col in zip(val_curves.items(), [PALETTE["navy"], PALETTE["amber"], PALETTE["emerald"]]):
    axes[0].loglog(alphas, scores, marker="o", label=label, color=col)
axes[0].set_xlabel(r"Ridge penalty $\\alpha$")
axes[0].set_ylabel("Validation 1-step NRMSE")
axes[0].set_title("Validation Model Selection (Bias–Variance Tradeoff)")
axes[0].legend()

# Right: test horizon error growth
horizons = ["1-step", "5-step", "10-step", "Full-run"]
keys = ["1_step_pooled_nrmse", "5_step_pooled_nrmse", "10_step_pooled_nrmse", "full_run_pooled_nrmse"]
x_pos = np.arange(len(horizons))
width = 0.25
for offset, (name, col) in enumerate([
    ("Linear Ridge", PALETTE["navy"]),
    ("Nonlinear Ridge", PALETTE["amber"]),
    ("Sqrt-Physics Ridge", PALETTE["emerald"]),
]):
    vals = [summary[name][k] for k in keys]
    axes[1].bar(x_pos + (offset - 1) * width, vals, width=width, label=name, color=col, alpha=0.9)
axes[1].set_yscale("log")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(horizons)
axes[1].set_ylabel("Held-Out Test NRMSE (log scale)")
axes[1].set_title("Multi-Horizon Forecast Accuracy on 6 Independent Test Runs")
axes[1].legend()

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Key Takeaway
- **Physics-matched features (`Sqrt-Physics Ridge`) are a formidable predictor** on Torricelli gravity-flow tanks, achieving orders-of-magnitude lower NRMSE than linear models — yet it provides **no** built-in coordinate chart or phase/contraction guarantee.
- Any learned neural normal-form model must justify its value against *both* generic baselines (Linear/Nonlinear Ridge) and physics-matched comparators.
""",
        ),
    ],
)

# =============================================================================
# 02 - Differential-Geometric Normal Forms, Zero Dynamics & Affine Obstruction
# =============================================================================
write_nb(
    "02_normal_form_geometry_and_obstruction.ipynb",
    [
        (
            "md",
            """
# 02 — Differential-Geometric Normal Forms, Zero Dynamics & The Affine Obstruction Theorem

### Theoretical Foundation
From Prof. Andrea Bisoffi's *Nonlinear Control Systems* Course Notes **[N1, Secs. 2–19]** and *Isidori (1995), Chs. 1, 4–5*:
1. **Frobenius Involutivity (Sec. 18):** Input-annihilating internal coordinates $\\eta = \\phi(x)$ solving $D\\phi(x)G(x) = 0$ exist locally iff the input distribution $\\Delta = \\operatorname{span}\\{g_1,\\dots,g_m\\}$ is involutive ($[g_i, g_j] \\in \\Delta$).
2. **Minimum-Phase vs. Nonminimum-Phase Zero Dynamics (Sec. 10):** For Johansson's quadruple tank, the exact shear $e_1 = h_3 - c_2 h_2,\\; e_2 = h_4 - c_1 h_1$ annihilates $G$ identically ($De\\,G = 0$, $\\det DT = 1$). When $\\gamma_1 + \\gamma_2 > 1$, the exact physical Lyapunov potential $V(H;H^*)$ proves exponential convergence of the fixed-output zero dynamics; when $\\gamma_1 + \\gamma_2 < 1$, an unstable zero eigenvalue appears.
3. **Theorem 3 (Affine Internal Obstruction):** No $C^1$ local diffeomorphism $T(h) = (\\eta(h), h_1, h_2)$ satisfying $D\\eta\\,G = 0$ can make $\\dot{\\eta} = A(\\xi)\\eta + b(\\xi)$ exact on any open positive-height set. Stacking $q(e_i, \\xi_j)$ gives a matrix $Q$ whose singular values beyond index $6$ bound the unavoidable affine approximation error by Eckart–Young.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
from normalform_toolkit import (
    QuadrupleTank,
    check_chart,
    check_involutivity,
    obstruction_svd_diagnostic,
    tank_zero_dynamics_potential,
)

# 1. Frobenius Involutivity Test: Non-involutive counterexample vs. Quadruple Tank
g1_bad = lambda x: np.array([1.0, 0.0, x[1]])
g2_bad = lambda x: np.array([0.0, 1.0, 0.0])
inv_bad = check_involutivity([g1_bad, g2_bad], np.array([0.2, 0.0, 0.1]))

plant_mp = QuadrupleTank()                      # gamma1 + gamma2 = 1.30 > 1 (minimum phase)
plant_nmp = QuadrupleTank.nonminimum_phase()    # gamma1 + gamma2 = 0.77 < 1 (nonminimum phase)

g_mp = plant_mp.gain()
inv_tank = check_involutivity([lambda _x: g_mp[:, 0], lambda _x: g_mp[:, 1]], plant_mp.equilibrium([3.0, 3.0]))

print("Frobenius check — Non-involutive distribution g1=(1,0,x2), g2=(0,1,0):", inv_bad)
print("Frobenius check — QuadrupleTank input distribution                   :", inv_tank)

# 2. Exact physical normal-form chart audit
x_star_mp = plant_mp.equilibrium([3.0, 3.0])
chart_audit = check_chart(plant_mp.chart(), g_mp, np.vstack([x_star_mp, x_star_mp + 0.25]))
print("\\nExact QuadrupleTank Chart Audit:")
for k, v in chart_audit.items():
    print(f"  {k:28s}: {v:.3e}")
""",
        ),
        (
            "md",
            """
### Visualizing Zero-Dynamics Phase Portraits & Physical Lyapunov Sublevel $V(H;H^*)$
Below we compare the **fixed-output zero-dynamics vector field** in upper-tank coordinates $(h_3, h_4)$ for the minimum-phase vs. nonminimum-phase valve configurations, overlaying the exact analytical Lyapunov sublevel $V(H;H^*) < V_{\\text{boundary}}$ (where $\\dot{V} = -\\Delta F^T PC \\Delta F < 0$ everywhere!).
""",
        ),
        (
            "code",
            """
from normalform_toolkit.geometry import numerical_jacobian

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))

for ax, plant, title in [
    (axes[0], plant_mp, r"Minimum-Phase Zero Dynamics ($\\gamma_1+\\gamma_2=1.30>1$)"),
    (axes[1], plant_nmp, r"Nonminimum-Phase Zero Dynamics ($\\gamma_1+\\gamma_2=0.77<1$)"),
]:
    x_eq = plant.equilibrium([3.0, 3.0])
    xi_eq = x_eq[:2]
    h3_eq, h4_eq = x_eq[2], x_eq[3]
    c1, c2 = plant.shear_coefficients()

    # Exact fixed-output zero dynamics: h_upper_dot = q(e, xi_eq) with e = (h3 - c2*h2_eq, h4 - c1*h1_eq)
    def zd_rhs(h_u):
        e = np.array([h_u[0] - c2 * xi_eq[1], h_u[1] - c1 * xi_eq[0]])
        return plant.internal_drift(e, xi_eq)

    j_zd = numerical_jacobian(zd_rhs, np.array([h3_eq, h4_eq]))
    eigs_zd = np.linalg.eigvals(j_zd)

    h3_grid = np.linspace(max(0.25, h3_eq - 2.2), h3_eq + 2.8, 22)
    h4_grid = np.linspace(max(0.25, h4_eq - 2.2), h4_eq + 2.8, 22)
    H3, H4 = np.meshgrid(h3_grid, h4_grid)
    U, V_vec = np.zeros_like(H3), np.zeros_like(H4)
    V_pot = np.zeros_like(H3)

    for i in range(H3.shape[0]):
        for j in range(H3.shape[1]):
            vec = zd_rhs(np.array([H3[i, j], H4[i, j]]))
            U[i, j], V_vec[i, j] = vec[0], vec[1]
            if plant.phase_margin > 0:
                V_pot[i, j] = tank_zero_dynamics_potential(plant, np.array([H3[i, j], H4[i, j]]), xi_eq)["V"]

    if plant.phase_margin > 0:
        v_bnd = tank_zero_dynamics_potential(plant, np.array([h3_eq, h4_eq]), xi_eq)["V_boundary"]
        levels = np.linspace(0.05 * v_bnd, v_bnd, 6)
        cs = ax.contour(H3, H4, V_pot, levels=levels, colors=PALETTE["emerald"], linewidths=1.2, alpha=0.85)
        ax.contour(H3, H4, V_pot, levels=[v_bnd], colors=PALETTE["crimson"], linewidths=2.0, linestyles="--")
        ax.clabel(cs, fmt="%.3f", fontsize=7.5)

    ax.streamplot(H3, H4, U, V_vec, color=PALETTE["navy"], density=1.15, linewidth=1.0, arrowsize=1.1)
    ax.plot(h3_eq, h4_eq, "o", color=PALETTE["crimson"], ms=8, label=f"Equilibrium $H^*$")
    ax.set_xlabel("$h_3$ (cm)")
    ax.set_ylabel("$h_4$ (cm)")
    ax.set_title(f"{title}\\n" + rf"$\\lambda(D_H q) = ({eigs_zd[0].real:+.4f},\\; {eigs_zd[1].real:+.4f})\\;\\mathrm{{s}}^{{-1}}$")
    ax.legend(loc="upper right")

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Numerical Witness of Theorem 3 (Affine Internal Obstruction)
By **Theorem 3**, the family of physical internal fields $e \\mapsto q(e, \\xi)$ parameterized by $\\xi=(h_1,h_2)$ has **infinite** linear span (proved via the translated-square-root Vandermonde Wronskian), whereas affine vector fields on $\\mathbb{R}^2$ have dimension at most $2^2 + 2 = 6$.

Below we evaluate $q(e_i, \\xi_j)$ on a common $10 \\times 10$ positive-height internal grid across $16$ distinct output values $\\xi_j$ and inspect the singular-value spectrum of $Q$. Notice two subtle scientific lessons:
1. Singular values $\\sigma_7, \\sigma_8, \\dots$ are strictly nonzero (confirming $\\operatorname{rank}(Q) > 6$ and proving exact common-chart affine realizability is impossible).
2. The quantitative Frobenius tail beyond rank 6 is **small** relative to $\\sigma_1$ — explaining why local affine approximations can still achieve decent numerical accuracy on narrow operating boxes while remaining structurally inexact!
""",
        ),
        (
            "code",
            """
e_star = plant_mp.chart().encode(x_star_mp)[:2]
e_grid = np.array([
    [e_star[0] + de1, e_star[1] + de2]
    for de1 in np.linspace(-1.0, 2.5, 10)
    for de2 in np.linspace(-1.0, 2.5, 10)
])
xi_samples = np.array([
    [x_star_mp[0] + d1, x_star_mp[1] + d2]
    for d1 in np.linspace(-2.0, 3.0, 4)
    for d2 in np.linspace(-2.0, 3.0, 4)
])

svd_report = obstruction_svd_diagnostic(plant_mp.internal_drift, e_grid, xi_samples, affine_dim=6)
sv = svd_report["singular_values"]
print(f"Stacked drift matrix Q shape            : {svd_report['matrix_shape']}")
print(f"sigma_6 (last affine-compatible mode)   : {sv[5]:.4e}")
print(f"sigma_7 (first obstructed mode > rank 6): {sv[6]:.4e}")
print(f"Eckart-Young rank-6 Frobenius tail      : {svd_report['eckart_young_tail_frobenius']:.4e}")
print(f"Relative tail ||Q - Q_6||_F / ||Q||_F   : {svd_report['relative_tail']:.4e}")

fig, ax = plt.subplots(figsize=(8.2, 4.0))
idx = np.arange(1, len(sv) + 1)
bar_colors = [PALETTE["navy"] if i <= 6 else PALETTE["crimson"] for i in idx]
ax.semilogy(idx, sv, color=PALETTE["slate"], lw=1.2, alpha=0.6)
ax.scatter(idx, sv, c=bar_colors, s=60, zorder=3)
ax.axvline(6.5, color=PALETTE["crimson"], ls="--", lw=1.5, label=r"Max dimension of $\\mathrm{Aff}(\\mathbb{R}^2)$ = 6")
ax.set_xticks(idx)
ax.set_xlabel("Singular value index $j$")
ax.set_ylabel(r"Singular value $\\sigma_j(Q)$ (log scale)")
ax.set_title("Eckart–Young Singular-Value Witness of Theorem 3 (Affine Internal Obstruction)")
ax.legend()
plt.tight_layout()
plt.show()
""",
        ),
    ],
)

# =============================================================================
# 03 - Deep Learning Normal-Form Architectures & Structural Audits
# =============================================================================
write_nb(
    "03_neural_normal_form_architectures.ipynb",
    [
        (
            "md",
            """
# 03 — Neural Normal-Form Architectures: Unconstrained Autoencoder vs. Geometry-Constrained Contracting Network

### Deep Learning Meets Geometric Control
This notebook contrasts two neural normal-form designs trained on the **exact same** quadruple-tank trajectories:

1. **Unconstrained `NormalFormAE`** *(Montiglio, 2026)*:
   - Learns encoder $T_\\theta$, decoder $D_\\theta$, input-free internal drift $q_\\theta(\\eta,\\xi)$, and external dynamics $a_\\theta(\\eta,\\xi) + B_\\theta(\\eta,\\xi)u$.
   - Invertibility is only encouraged via reconstruction loss and must be audited via **Proposition 1**: $\\lVert J_D(T(x))J_T(x) - I\\rVert_2 \\le \\varepsilon < 1 \\implies \\sigma_{\\min}(J_T) \\ge (1-\\varepsilon)/\\lVert J_D\\rVert_2$.
   - Physical input annihilation $D\\eta\\,G_p = 0$ and internal contraction are **not** enforced by architecture.

2. **Geometry- & Contraction-Constrained `StructuredNormalFormNet`**:
   - **Exact Diffeomorphic Encoder** (`InvertibleCouplingChart`, *Dinh et al., ICLR 2017*): RealNVP coupling layers composed with the output-anchored physical shear $\\implies$ exact analytic inverse (zero reconstruction error) and $\\det DT \\equiv 1$ globally.
   - **Nonaffine Contracting Internal Law** (`ContractingInternal`, *Lohmiller & Slotine 1998; Jaffe et al., NeurIPS 2024*):
     $$q_\\theta(\\eta,\\xi) = -Kd + c\\lambda_{\\min}(K)\\bar{V}[\\tanh(\\bar{W}d + b(\\xi)) - \\tanh(b(\\xi))], \\quad \\lVert\\bar{V}\\rVert_2, \\lVert\\bar{W}\\rVert_2 < 1$$
     guaranteeing $\\operatorname{sym}(D_\\eta q_\\theta) \\preceq -(1-c)\\lambda_{\\min}(K)I$ **everywhere** (Proposition 2), while circumventing the affine obstruction (Theorem 3)!
   - **RK2 Midpoint Integrator** *(Chen et al., NeurIPS 2018)* + multi-step horizon loss.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
import torch
from normalform_toolkit import (
    NormalFormAE,
    QuadrupleTank,
    StructuredNormalFormNet,
    fit_autoencoder,
    fit_scaler,
    fit_structured_normal_form,
    generate_tank_trajectory,
    make_transitions,
    sampled_structure_diagnostics,
)

torch.set_num_threads(2)
plant = QuadrupleTank()
train_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=160, dt=1.0) for s in range(1, 7)]
val_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=160, dt=1.0) for s in range(101, 104)]
test_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=160, dt=1.0) for s in range(201, 204)]

tr_x, tr_u, tr_y = make_transitions(train_trajs)
va_x, va_u, va_y = make_transitions(val_trajs)
x_scaler = fit_scaler(tr_x)
u_scaler = fit_scaler(tr_u)

# 1. Train unconstrained NormalFormAE on normalized transitions
ae = NormalFormAE(state_dim=4, input_dim=2, internal_dim=2, width=24, integrator="midpoint")
ae_hist = fit_autoencoder(
    ae,
    (x_scaler.transform(tr_x), u_scaler.transform(tr_u), x_scaler.transform(tr_y)),
    (x_scaler.transform(va_x), u_scaler.transform(va_u), x_scaler.transform(va_y)),
    dt=1.0,
    epochs=110,
    batch_size=64,
    learning_rate=3e-3,
    seed=11,
)

# 2. Train geometry- & contraction-constrained StructuredNormalFormNet with 5-step rollout loss
init_b = (plant.chart().matrix[2:] @ plant.gain())
snet = StructuredNormalFormNet(
    base_matrix=plant.chart().matrix,
    internal_dim=2,
    input_dim=2,
    k_internal=np.diag([0.04, 0.05]),
    width=24,
    n_coupling_blocks=2,
    residual_fraction=0.80,
    init_external_gain=init_b,
    x_mean=x_scaler.mean,
    x_std=x_scaler.std,
)
snet_hist = fit_structured_normal_form(
    snet,
    train_trajs,
    val_trajs,
    x_scaler.std,
    horizon=5,
    epochs=130,
    batch_size=64,
    learning_rate=4e-3,
    seed=11,
)

print(f"NormalFormAE            selected epoch {ae_hist.selected_epoch:3d} | min val loss = {min(ae_hist.val_loss):.6f}")
print(f"StructuredNormalFormNet selected epoch {snet_hist.selected_epoch:3d} | min val loss = {min(snet_hist.val_loss):.6f}")
print(f"Analytic contraction floor alpha = -(1-c)*lambda_min(K) = -{snet.internal.contraction_rate_lower_bound:.5f} s^-1")
""",
        ),
        (
            "md",
            """
### Training Diagnostics & Side-by-Side Structural Audit
We now audit both frozen checkpoints on held-out test states, checking:
- Encoder invertibility $\\sigma_{\\min}(J_T)$ and Proposition 1 cycle residual $\\lVert J_D J_T - I \\rVert_2$;
- Reconstruction error $\\lVert D(T(x)) - x \\rVert_2$;
- External input-gain conditioning $\\sigma_{\\min}(B)$;
- Internal contraction bound $\\lambda_{\\max}(\\operatorname{sym}(D_\\eta q))$;
- Physical input-annihilation residual $\\lVert D\\eta\\, G_p \\rVert_2$.
""",
        ),
        (
            "code",
            """
probe_states_phys = test_trajs[0].x[::10]
probe_states_norm = x_scaler.transform(probe_states_phys)
# Transform physical gain into normalized coordinates for fair AE comparison
g_norm = np.diag(1.0 / x_scaler.std) @ plant.gain() @ np.diag(u_scaler.std)

audit_ae = sampled_structure_diagnostics(ae, probe_states_norm, physical_gain=g_norm)
audit_snet = sampled_structure_diagnostics(snet, probe_states_phys, physical_gain=plant.gain())

print(f"{'Structural Diagnostic':38s} | {'NormalFormAE':>14s} | {'StructuredNet':>14s}")
print("-" * 74)
for key in [
    "min_encoder_singular_value",
    "max_cycle_jacobian_residual",
    "max_reconstruction_error",
    "min_external_gain_singular_value",
    "max_internal_symmetric_eigenvalue",
    "max_physical_input_annihilation_error",
]:
    print(f"{key:38s} | {audit_ae[key]:14.4e} | {audit_snet[key]:14.4e}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

# Left: learning curves
axes[0].semilogy(ae_hist.train_loss, label="NormalFormAE train", color=PALETTE["amber"], ls="--")
axes[0].semilogy(ae_hist.val_loss, label="NormalFormAE val", color=PALETTE["amber"])
axes[0].semilogy(snet_hist.train_loss, label="StructuredNet train", color=PALETTE["navy"], ls="--")
axes[0].semilogy(snet_hist.val_loss, label="StructuredNet val", color=PALETTE["navy"])
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss (log scale)")
axes[0].set_title("Training & Validation Loss Curves")
axes[0].legend(fontsize=8.5)

# Right: direct verification of Proposition 2 contraction on perturbed latent trajectories
xi_const = torch.tensor(plant.equilibrium([3.0, 3.0])[:2], dtype=torch.float64).unsqueeze(0)
xi_const_n = (xi_const - snet.internal.xi_mean) / snet.internal.xi_std
eta_eq = (snet.internal.eta_mean + snet.internal.reference(xi_const_n)).detach()
rng = np.random.default_rng(3)
t_grid = np.linspace(0, 120, 241)
dt_c = t_grid[1] - t_grid[0]
alpha = snet.internal.contraction_rate_lower_bound

for trial, col in enumerate([PALETTE["navy"], PALETTE["teal"], PALETTE["purple"], PALETTE["emerald"]]):
    eta = eta_eq + torch.tensor(rng.normal(0.0, 1.2, size=(1, 2)), dtype=torch.float64)
    dists = [float(torch.linalg.norm(eta - eta_eq))]
    with torch.no_grad():
        for _ in range(len(t_grid) - 1):
            k1 = snet.internal(eta, xi_const)
            k2 = snet.internal(eta + 0.5 * dt_c * k1, xi_const)
            eta = eta + dt_c * k2
            dists.append(float(torch.linalg.norm(eta - eta_eq)))
    axes[1].semilogy(t_grid, np.array(dists) / dists[0], color=col, label=f"Perturbed IC #{trial + 1}")

axes[1].semilogy(t_grid, np.exp(-alpha * t_grid), "k--", lw=2.0, label=rf"Certified envelope $e^{{-\\alpha t}}$ ($\\alpha={alpha:.4f}$)")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel(r"Normalized distance $\\|\\eta(t) - \\eta^*\\| / \\|\\eta(0) - \\eta^*\\|$")
axes[1].set_title("Proposition 2 Verification: Latent Contraction at Fixed Output")
axes[1].legend(fontsize=8.2)

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Key Takeaway
Look at the structural audit table above:
- `StructuredNormalFormNet` achieves **machine-precision reconstruction error ($\\sim 10^{-15}$)**, **exact cycle-Jacobian identity ($\\lVert J_D J_T - I \\rVert_2 \\sim 10^{-15}$)**, and a **strictly negative symmetric internal Jacobian** guaranteed below $-\\alpha$.
- By contrast, `NormalFormAE` has nonzero physical input-annihilation residual $\\lVert D\\eta\\,G_p \\rVert_2$ and no architectural contraction floor.
- *Caution:* Notice that `StructuredNormalFormNet` still has a small nonzero `max_physical_input_annihilation_error` whenever coupling layers depend on $\\xi$ — reminding us that $\\xi$-dependent coupling changes the internal coordinate's derivative with respect to $\\xi$ (and must be tracked in $\\Delta$ via Eq. 12 of `docs/THEORY.md`)!
""",
        ),
    ],
)

# =============================================================================
# 04 - Multi-Horizon Held-Out Evaluation & Paired Scenario Statistics
# =============================================================================
write_nb(
    "04_multistep_evaluation_and_statistics.ipynb",
    [
        (
            "md",
            """
# 04 — Multi-Horizon Held-Out Evaluation & Paired Scenario Bootstrap

### Experimental Rigor in System Identification
Single-step metrics and pooled averages can hide failure modes:
1. **Free-running simulation** (initialized once at $t=0$, rolling forward open-loop using only recorded commands) tests long-horizon stability and drift accumulation.
2. **Paired scenario bootstrap** must resample **independent experimental units** (distinct randomized trajectories or plants) — never autocorrelated timestamps within a single trajectory.
3. All models below are **frozen** on training/validation data before touching the 12 independent test trajectories.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
import torch
from normalform_toolkit import (
    NormalFormAE,
    PersistenceDynamics,
    QuadrupleTank,
    StructuredNormalFormNet,
    evaluate_horizons,
    fit_autoencoder,
    fit_scaler,
    fit_structured_normal_form,
    generate_tank_trajectory,
    make_transitions,
    paired_bootstrap,
    rollout,
    select_ridge_model,
)

torch.set_num_threads(2)
plant = QuadrupleTank()
train_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=160, dt=1.0) for s in range(1, 7)]
val_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=160, dt=1.0) for s in range(101, 104)]
# 12 genuinely independent test trajectories
test_trajs = [generate_tank_trajectory(plant, seed=s, n_steps=160, dt=1.0) for s in range(301, 313)]

tr_data = make_transitions(train_trajs)
va_data = make_transitions(val_trajs)
x_scaler = fit_scaler(tr_data[0])
u_scaler = fit_scaler(tr_data[1])

# Fit and freeze all comparators strictly on train/val
lin_ridge, _, _ = select_ridge_model(tr_data, va_data, x_scaler.std, mode="linear")
nl_ridge, _, _ = select_ridge_model(tr_data, va_data, x_scaler.std, mode="nonlinear")
sqrt_ridge, _, _ = select_ridge_model(tr_data, va_data, x_scaler.std, mode="sqrt")

ae = NormalFormAE(4, 2, 2, width=24, integrator="midpoint")
fit_autoencoder(
    ae,
    (x_scaler.transform(tr_data[0]), u_scaler.transform(tr_data[1]), x_scaler.transform(tr_data[2])),
    (x_scaler.transform(va_data[0]), u_scaler.transform(va_data[1]), x_scaler.transform(va_data[2])),
    dt=1.0, epochs=100, learning_rate=3e-3, seed=19,
)

snet = StructuredNormalFormNet(
    base_matrix=plant.chart().matrix,
    internal_dim=2, input_dim=2,
    k_internal=np.diag([0.04, 0.05]),
    width=24, n_coupling_blocks=2, residual_fraction=0.80,
    init_external_gain=plant.chart().matrix[2:] @ plant.gain(),
    x_mean=x_scaler.mean, x_std=x_scaler.std,
)
fit_structured_normal_form(snet, train_trajs, val_trajs, x_scaler.std, horizon=5, epochs=130, learning_rate=4e-3, seed=19)

models = {
    "Persistence": PersistenceDynamics().step,
    "Linear Ridge": lin_ridge.step,
    "Nonlinear Ridge": nl_ridge.step,
    "NormalFormAE": lambda x, u: ae.step_numpy(x, u, 1.0, x_scaler, u_scaler),
    "StructuredNormalFormNet": lambda x, u: snet.step_numpy(x, u, 1.0),
    "Sqrt-Physics Ridge": sqrt_ridge.step,
}

evals = {}
print(f"{'Model':24s} | {'1-step':>9s} | {'5-step':>9s} | {'10-step':>9s} | {'Full-run':>9s}")
print("-" * 74)
for name, step_fn in models.items():
    ev = evaluate_horizons(step_fn, test_trajs, x_scaler.std, horizons=(1, 5, 10))
    evals[name] = ev
    print(
        f"{name:24s} | {ev['1_step_pooled_nrmse']:9.5f} | {ev['5_step_pooled_nrmse']:9.5f} | "
        f"{ev['10_step_pooled_nrmse']:9.5f} | {ev['full_run_pooled_nrmse']:9.5f}"
    )
""",
        ),
        (
            "md",
            """
### Paired Scenario Bootstrap & Open-Loop Free-Running Trajectory Comparison
We compute 95% paired scenario bootstrap confidence intervals for `StructuredNormalFormNet` against `Linear Ridge`, `NormalFormAE`, and `Sqrt-Physics Ridge` across the 12 independent test runs, and visualize a free-running 160-second rollout.
""",
        ),
        (
            "code",
            """
comparisons = [
    ("Structured vs Linear Ridge (10-step)", evals["Linear Ridge"]["10_step_per_traj"], evals["StructuredNormalFormNet"]["10_step_per_traj"]),
    ("Structured vs NormalFormAE (10-step)", evals["NormalFormAE"]["10_step_per_traj"], evals["StructuredNormalFormNet"]["10_step_per_traj"]),
    ("Structured vs Sqrt Ridge (10-step)", evals["Sqrt-Physics Ridge"]["10_step_per_traj"], evals["StructuredNormalFormNet"]["10_step_per_traj"]),
    ("Structured vs Linear Ridge (Full-run)", evals["Linear Ridge"]["full_run_per_traj"], evals["StructuredNormalFormNet"]["full_run_per_traj"]),
]

means, lows, highs, labels = [], [], [], []
print("Paired Relative Improvement (positive = StructuredNormalFormNet beats comparator):")
for label, base, cand in comparisons:
    mean_gain, (lo, hi) = paired_bootstrap(base, cand, seed=17)
    means.append(mean_gain * 100)
    lows.append((mean_gain - lo) * 100)
    highs.append((hi - mean_gain) * 100)
    labels.append(label)
    print(f"  {label:40s}: {mean_gain*100:+6.2f}%  (95% CI: [{lo*100:+6.2f}%, {hi*100:+6.2f}%])")

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

# Left: free-running 160 s open-loop rollout on test trajectory #0 (lower tank h1)
traj0 = test_trajs[0]
t = traj0.time
axes[0].plot(t, traj0.x[:, 0], color="black", lw=2.2, label="Physical truth $h_1$")
for name, col, ls in [
    ("Linear Ridge", PALETTE["slate"], "--"),
    ("NormalFormAE", PALETTE["amber"], "-."),
    ("StructuredNormalFormNet", PALETTE["navy"], "-"),
    ("Sqrt-Physics Ridge", PALETTE["emerald"], ":"),
]:
    pred = rollout(models[name], traj0.x[0], traj0.u)
    axes[0].plot(t, pred[:, 0], color=col, ls=ls, label=name)
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("$h_1$ (cm)")
axes[0].set_title("Free-Running 160 s Open-Loop Rollout (Test Trajectory #1)")
axes[0].legend(fontsize=8.2)

# Right: forest plot of paired bootstrap 95% CIs
y_idx = np.arange(len(labels))
axes[1].axvline(0.0, color=PALETTE["crimson"], ls="--", lw=1.2)
axes[1].errorbar(means, y_idx, xerr=[lows, highs], fmt="o", color=PALETTE["navy"], capsize=5, lw=1.8)
axes[1].set_yticks(y_idx)
axes[1].set_yticklabels(labels, fontsize=8.5)
axes[1].set_xlabel("Relative RMSE Improvement (%) — Higher Favors StructuredNet")
axes[1].set_title("Paired Scenario Bootstrap (12 Independent Test Runs)")

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Key Takeaway
- Normalizing latent MLP inputs (`x_mean`, `x_std`) prevents `Tanh` saturation while preserving the exact diffeomorphism inverse and global contraction bound, letting `StructuredNormalFormNet` dramatically outperform the unconstrained `NormalFormAE` across both 10-step and full-run horizons.
- At the same time, the paired bootstrap forest plot shows where physics-matched regression (`Sqrt-Physics Ridge`) and generic polynomial/trig regression still hold an edge on clean synthetic tank trajectories, consistent with the measured benchmarks **E2–E4**.
""",
        ),
    ],
)

# =============================================================================
# 05 - Matched Closed-Loop Sample-and-Hold Control Trial
# =============================================================================
write_nb(
    "05_closed_loop_control_comparison.ipynb",
    [
        (
            "md",
            """
# 05 — Matched Physical Closed-Loop Control Trial (Nominal & Shifted Plants)

### Control-Theoretic Principles Tested Here
From Prof. Andrea Bisoffi's *Course Notes [N2, Secs. 4–6]* and benchmarks **E5–E6**:
1. **Model forecast gain $\\neq$ closed-loop control gain:** Prediction accuracy on open-loop data does not automatically guarantee better tracking under sample-and-hold, saturation $[1.5, 4.5]\\;\\mathrm{V}$, anti-windup, and plant-model mismatch.
2. **Coordinate-invariance rule:** If an internal chart $\\eta(x)$ does *not* enter the physical command $u$, changing $\\eta$ cannot change the closed-loop trajectory. To test whether a learned internal coordinate helps control, it must actively enter $u$ and be compared against a matched analytical internal feature under the **same gain budget**.
3. **Integral action removes plant-shift bias:** Pure proportional feedback linearization suffers steady-state offset under parameter perturbations; adding outer output-error integration with conditional anti-windup restores zero steady-state tracking error for voltage-feasible targets.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
from normalform_toolkit import (
    FeedbackLinearizationPIController,
    PIController,
    QuadrupleTank,
    RidgeDynamics,
    generate_tank_trajectory,
    make_transitions,
    simulate_closed_loop,
)

# Nominal plant used to design/identify controllers, plus a perturbed physical plant (+12% outlet, -8% pump gain)
nom_plant = QuadrupleTank()
shifted_plant = nom_plant.perturbed(
    outlet_scale=(1.12, 0.92, 1.08, 0.95),
    pump_scale=(0.94, 1.05),
    gamma_delta=(0.02, -0.02),
)

# Fit an affine model on nominal trajectories for the model-based FBL-PI arm
train_trajs = [generate_tank_trajectory(nom_plant, seed=s, n_steps=160, dt=1.0) for s in range(1, 7)]
lin_model = RidgeDynamics("linear", alpha=1e-4).fit(*make_transitions(train_trajs))
# Continuous-time external drift/gain extracted from linear discrete model: (x_next - x)/dt = a(x) + B u
w_lin = lin_model.weights  # rows: [1, x(4), u(2)]
b_lin_ext = w_lin[5:7, :2].T  # shape (2, 2)

def lin_drift_ext(x):
    return w_lin[0, :2] + x @ w_lin[1:5, :2]

# Exact physical nominal external drift/gain for ideal nominal FBL-PI comparator
g_nom_ext = nom_plant.gain()[:2, :]
def phys_drift_ext(x):
    return nom_plant.drift(x)[:2]

# Analytical internal-error feature for testing chart-dependent internal feedback
chart_nom = nom_plant.chart()
def analytical_internal_error(x, ref):
    e_curr = chart_nom.encode(x)[:2]
    h_u_star = nom_plant.upper_equilibrium_for_output(ref)
    e_star = chart_nom.encode(np.concatenate([ref, h_u_star]))[:2]
    return e_curr - e_star

# Define matched 2-second sample-and-hold reference step scenario (160 steps = 320 s)
dt_ctrl = 2.0
n_ctrl = 160
u_nom = np.array([3.0, 3.0])
x0_nom = nom_plant.equilibrium(u_nom)
ref_step = np.tile(x0_nom[:2] + np.array([1.2, -0.9]), (n_ctrl, 1))
ref_step[:20] = x0_nom[:2]  # hold nominal for first 40 s, then apply step

# Verify target voltage feasibility on both nominal and shifted plants
for lbl, p in [("Nominal plant", nom_plant), ("Shifted plant", shifted_plant)]:
    u_req = p.steady_voltage_for_output(ref_step[-1])
    feasible = np.all((u_req >= p.u_min) & (u_req <= p.u_max))
    print(f"{lbl:15s} | required steady u* = {np.round(u_req, 3)} V | voltage feasible: {feasible}")
""",
        ),
        (
            "md",
            """
### Running Matched Arms on Both Nominal and Shifted Plants
All four controllers operate under identical 2 s zero-order hold, identical actuator saturation $[1.5, 4.5]\\;\\mathrm{V}$, identical anti-windup rules, and identical ODE tolerances (`rtol=1e-9, atol=1e-11`):
1. **Direct Output PI** (model-free baseline)
2. **FBL-P (no integral)** — demonstrates steady-state bias on the shifted plant
3. **FBL-PI (Nominal Model)** — exact external cancellation + output integral action
4. **FBL-PI + Internal Feedback** — adds $k_\\eta (\\eta - \\eta^*(r))$ directly into $v$ (cf. benchmark E6)
""",
        ),
        (
            "code",
            """
u_min = np.array(nom_plant.u_min)
u_max = np.array(nom_plant.u_max)

def run_suite(eval_plant):
    x0 = eval_plant.equilibrium(u_nom)
    arms = {}

    # 1. Direct Output PI
    pi = PIController(kp=np.array([0.35, 0.35]), ki=np.array([0.012, 0.012]), u_min=u_min, u_max=u_max, integral=np.zeros(2))
    arms["Direct PI"] = simulate_closed_loop(
        eval_plant.rhs, eval_plant.output,
        lambda x, y, r, dt: pi.command(y - r, dt, feedforward=u_nom),
        x0, ref_step, dt_ctrl,
    )

    # 2. FBL-P (proportional only -> reveals steady-state bias under parameter shift)
    fbl_p = FeedbackLinearizationPIController(
        drift_fn=phys_drift_ext, gain_fn=lambda _x: g_nom_ext,
        kp=np.array([0.035, 0.035]), ki=np.array([0.0, 0.0]),
        u_min=u_min, u_max=u_max, integral=np.zeros(2),
    )
    arms["FBL-P (no integral)"] = simulate_closed_loop(
        eval_plant.rhs, eval_plant.output, fbl_p.command, x0, ref_step, dt_ctrl
    )

    # 3. FBL-PI (model-based external cancellation + integral)
    fbl_pi = FeedbackLinearizationPIController(
        drift_fn=lin_drift_ext, gain_fn=lambda _x: b_lin_ext,
        kp=np.array([0.035, 0.035]), ki=np.array([0.0025, 0.0025]),
        u_min=u_min, u_max=u_max, integral=np.zeros(2),
    )
    arms["FBL-PI (Affine)"] = simulate_closed_loop(
        eval_plant.rhs, eval_plant.output, fbl_pi.command, x0, ref_step, dt_ctrl
    )

    # 4. FBL-PI + Analytical Internal Error Feedback
    fbl_int = FeedbackLinearizationPIController(
        drift_fn=lin_drift_ext, gain_fn=lambda _x: b_lin_ext,
        kp=np.array([0.035, 0.035]), ki=np.array([0.0025, 0.0025]),
        u_min=u_min, u_max=u_max, integral=np.zeros(2),
        internal_feedback_fn=analytical_internal_error, k_eta=0.005,
    )
    arms["FBL-PI + Internal FB"] = simulate_closed_loop(
        eval_plant.rhs, eval_plant.output, fbl_int.command, x0, ref_step, dt_ctrl
    )
    return arms

res_nom = run_suite(nom_plant)
res_shift = run_suite(shifted_plant)

print(f"{'Controller Arm':22s} | {'Nom RMSE':>9s} | {'Shift RMSE':>10s} | {'Shift Final':>11s} | {'Shift Clips':>11s}")
print("-" * 76)
for name in res_nom:
    rn, rs = res_nom[name], res_shift[name]
    print(f"{name:22s} | {rn['output_rmse']:9.4f} | {rs['output_rmse']:10.4f} | {rs['final_window_rmse']:11.5f} | {rs['clipped_steps']:11d}")

fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), sharex=True)
arm_styles = [
    ("Direct PI", PALETTE["slate"], "--"),
    ("FBL-P (no integral)", PALETTE["crimson"], ":"),
    ("FBL-PI (Affine)", PALETTE["navy"], "-"),
    ("FBL-PI + Internal FB", PALETTE["teal"], "-."),
]

t_ref = np.arange(1, n_ctrl + 1) * dt_ctrl
for col_i, (label, suite) in enumerate([("Nominal Plant", res_nom), ("Shifted Plant (+12% outlet, -6% pump)", res_shift)]):
    axes[0, col_i].step(t_ref, ref_step[:, 0], where="post", color="black", lw=1.6, ls="--", label="Reference $r_1$")
    for name, color, ls in arm_styles:
        axes[0, col_i].plot(suite[name]["time"], suite[name]["outputs"][:, 0], color=color, ls=ls, label=name)
        axes[1, col_i].step(t_ref, suite[name]["commands"][:, 0], where="post", color=color, ls=ls, label=name)
    axes[0, col_i].set_title(f"{label} — Output $h_1$ Tracking")
    axes[0, col_i].set_ylabel("$h_1$ (cm)")
    axes[1, col_i].axhline(1.5, color=PALETTE["crimson"], ls=":", lw=1.0)
    axes[1, col_i].axhline(4.5, color=PALETTE["crimson"], ls=":", lw=1.0)
    axes[1, col_i].set_ylabel("Pump voltage $v_1$ (V)")
    axes[1, col_i].set_xlabel("Time (s)")

axes[0, 0].legend(fontsize=8.0, loc="lower right")
plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Key Takeaway
- Without integral action (`FBL-P`), parameter shifts cause a large permanent tracking bias even though the closed-loop equilibrium remains locally stable.
- Adding integral action (`FBL-PI`) eliminates steady-state offset cleanly, while small internal-error feedback (`k_eta = 0.005`) produces negligible change — reflecting the same qualitative behavior observed in the multi-plant trial **E6**.
""",
        ),
    ],
)

# =============================================================================
# 06 - Stability Verification: Diagnostics, Coordinate Conjugacy & Residual Tubes
# =============================================================================
write_nb(
    "06_stability_verification_and_certificates.ipynb",
    [
        (
            "md",
            """
# 06 — Separating Numerical Stability Diagnostics from Physical Certificates

### Theorem 4 (Conditional Sampled-Loop Stability) & Coordinate Conjugacy
In nonlinear control *(Khalil 2002; Prof. A. Bisoffi Course Notes [N2, Sec. 4])*, a **local Jacobian eigenvalue check** proves exponential stability only in an arbitrarily small neighborhood of one equilibrium. A **regional physical certificate** (Theorem 4) requires:
1. Constructing the **actual sampled closed-loop map** $F_{p,r}(X)$ on the augmented state $X = (h, z_{\\text{int}}) \\in \\mathbb{R}^6$ (including ZOH plant flow, clipping, and anti-windup).
2. Proving a **uniform** contraction-plus-residual bound $d_{p,r}(F_{p,r}(X), X^*) \\le \\rho\\,d_{p,r}(X, X^*) + \\epsilon$ over a continuous parameter/reference box with $\\epsilon \\le (1 - \\rho)R$.
3. Verifying state positivity and actuator limits throughout each hold interval $[0, \\Delta t]$.

Below we compute the exact 6-state sampled closed-loop Jacobian $M_{p,r}$, solve the discrete Lyapunov equation $M^T P M - P = -Q$, verify **exact coordinate conjugacy** ($P_z = S^{-T} P S^{-1}$ yields the identical induced contraction factor and physical ellipsoid!), and visualize the **Theorem 4 residual tube** $\\epsilon / (1 - \\rho)$.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
from scipy.integrate import solve_ivp
from normalform_toolkit import (
    QuadrupleTank,
    conjugate_metric,
    quadratic_local_bound,
    residual_tube,
    sampled_jacobian,
    solve_discrete_lyapunov,
)

plant = QuadrupleTank()
dt = 2.0
u_star = np.array([3.0, 3.0])
h_star = plant.equilibrium(u_star)
r_star = h_star[:2].copy()
kp = np.array([0.35, 0.35])
ki = np.array([0.012, 0.012])

# Actual 6-state augmented sampled closed-loop map X = (h1, h2, h3, h4, z1, z2)
def closed_loop_step(X, p_plant=plant, ref=r_star):
    h, z_int = X[:4], X[4:]
    e_y = h[:2] - ref
    u = np.clip(u_star - kp * e_y - ki * z_int, p_plant.u_min, p_plant.u_max)
    sol = solve_ivp(lambda _t, y: p_plant.rhs(y, u), (0.0, dt), h, rtol=1e-10, atol=1e-12)
    z_next = z_int + dt * e_y
    return np.concatenate([sol.y[:, -1], z_next])

X_star = np.concatenate([h_star, np.zeros(2)])
jac_info = sampled_jacobian(closed_loop_step, X_star)
M_nom = jac_info["jacobian"]

# Solve discrete Lyapunov equation M^T P M - P = -Q using balanced state weights
# (balancing height [cm] vs. integrator memory [cm*s] avoids ill-conditioned P)
Q_bal = np.diag([1.0, 1.0, 1.0, 1.0, 1e-3, 1e-3])
P_phys = solve_discrete_lyapunov(M_nom, Q_bal)
bound_phys = quadratic_local_bound([M_nom], P_phys)

# Verify exact Coordinate Conjugacy with the 6x6 augmented normal-form shear S = block_diag(T_chart, I_2)
S_aug = np.eye(6)
S_aug[:4, :4] = plant.chart().matrix
M_chart = S_aug @ M_nom @ np.linalg.inv(S_aug)
P_chart = conjugate_metric(P_phys, S_aug)
bound_chart = quadratic_local_bound([M_chart], P_chart)

print(f"Nominal 6-state sampled spectral radius rho(M)        : {jac_info['spectral_radius']:.6f}")
print(f"Direct physical induced P-norm   ||P^1/2 M P^-1/2||_2 : {bound_phys['max_sampled_p_norm']:.12f}")
print(f"Conjugate chart induced P_z-norm ||Pz^1/2 Mz Pz^-1/2||: {bound_chart['max_sampled_p_norm']:.12f}")
print(f"Exact conjugacy discrepancy                           : {abs(bound_phys['max_sampled_p_norm'] - bound_chart['max_sampled_p_norm']):.2e}")

# Screen a small finite grid of parameter-shifted plants under the SAME common quadratic P_phys
shifted_jacs = []
shifted_eigs = []
for ds in (-0.04, 0.0, 0.04):
    for dp in (-0.03, 0.03):
        p_s = plant.perturbed(outlet_scale=(1 + ds, 1 - ds, 1 + ds, 1 - ds), pump_scale=(1 + dp, 1 - dp))
        u_eq = p_s.steady_voltage_for_output(r_star)
        h_eq = p_s.equilibrium(u_eq)
        z_eq = (u_star - u_eq) / ki
        X_eq = np.concatenate([h_eq, z_eq])
        j_s = sampled_jacobian(lambda X: closed_loop_step(X, p_plant=p_s), X_eq)
        shifted_jacs.append(j_s["jacobian"])
        shifted_eigs.append(j_s["eigenvalues"])

common_screen = quadratic_local_bound(shifted_jacs, P_phys)
print(f"\\nFinite 6-plant common-P screen (DIAGNOSTIC ONLY): {common_screen}")
""",
        ),
        (
            "md",
            """
### Visualizing Eigenvalues, Residual-Tube Invariance (Theorem 4), and Empirical vs. Certified Contraction
On the left, we plot all closed-loop sampled eigenvalues inside the discrete unit disk $|\\lambda| < 1$. On the right, we plot the Theorem 4 residual-tube trajectory bound $d_k \\le \\rho^k d_0 + \\frac{\\epsilon}{1-\\rho}(1 - \\rho^k)$ for multiple uniform residual budgets $\\epsilon$, illustrating why small contraction margins $(1-\\rho)$ make $\\epsilon/(1-\\rho)$ extraordinarily sensitive to unmodeled physical residuals!
""",
        ),
        (
            "code",
            """
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

# Left: Discrete-time eigenvalues on the complex unit circle
theta = np.linspace(0, 2 * np.pi, 300)
axes[0].plot(np.cos(theta), np.sin(theta), "k--", lw=1.2, label=r"Stability boundary $|\\lambda| = 1$")
for idx, eigs in enumerate(shifted_eigs):
    axes[0].scatter(eigs.real, eigs.imag, color=PALETTE["teal"], alpha=0.55, s=36, label="Shifted plants" if idx == 0 else None)
axes[0].scatter(jac_info["eigenvalues"].real, jac_info["eigenvalues"].imag, color=PALETTE["crimson"], s=70, zorder=4, label="Nominal plant")
axes[0].set_aspect("equal")
axes[0].set_xlim(-0.2, 1.1)
axes[0].set_ylim(-0.65, 0.65)
axes[0].set_xlabel(r"$\\mathrm{Re}(\\lambda)$")
axes[0].set_ylabel(r"$\\mathrm{Im}(\\lambda)$")
axes[0].set_title(r"Sampled 6-State Closed-Loop Eigenvalues ($\\Delta t = 2$ s)")
axes[0].legend(loc="upper left")

# Right: Theorem 4 Residual-Tube Evolution & Invariance Limit
rho = bound_phys["max_sampled_p_norm"]
R_cand = 1.0e-2
k_steps = np.arange(0, 300)
d0 = 0.85 * R_cand

for eps, col in [(0.0, PALETTE["emerald"]), (1.0e-5, PALETTE["navy"]), (4.0e-5, PALETTE["amber"])]:
    tube = residual_tube(rho=rho, epsilon=eps, radius=R_cand)
    dk = (rho ** k_steps) * d0 + eps * (1.0 - rho ** k_steps) / (1.0 - rho)
    status = "invariant" if tube["invariant"] else "VIOLATES R"
    axes[1].plot(k_steps, dk, color=col, label=rf"$\\epsilon={eps:.0e}$ -> tube={tube['ultimate_radius']:.2e} ({status})")

axes[1].axhline(R_cand, color=PALETTE["crimson"], ls="--", lw=1.5, label=f"Candidate radius $R={R_cand:.0e}$")
axes[1].set_xlabel(r"Sample step $k$ ($2\\,\\mathrm{s}$ hold)")
axes[1].set_ylabel("Certified $P$-norm bound $d_k$")
axes[1].set_title(rf"Theorem 4 Residual-Tube Arithmetic ($\\rho={rho:.4f}$)")
axes[1].legend(fontsize=8.2)

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Verification Scope and Assumptions
- The finite 6-plant screen above is a **diagnostic**, *not* a formal continuous-parameter proof.
- Turning it into a formal regional theorem requires enclosing the entire continuous parameter/reference box with outward-rounded interval arithmetic, bounding the exact nonlinear Taylor remainder $L$, and verifying held-interval safety (as carried out numerically in benchmark **E5**, yielding $R_P = 2.218 \\times 10^{-4}$, i.e., $\\le 0.01075\\;\\mathrm{mm}$ height displacement).
""",
        ),
    ],
)

# =============================================================================
# 07 - Empirical Benchmark Evidence & System Portability Example
# =============================================================================
write_nb(
    "07_historical_evidence_and_portability_guide.ipynb",
    [
        (
            "md",
            """
# 07 — Empirical Benchmark Evidence & System Portability Example

This notebook covers two topics:
1. **Benchmark Summary:** Load and plot the empirical results in `examples/reported_results.json` across measured physical datasets (DaISy power plant, InTaSet 2025 four-tank rig, KUKA KR300 industrial robot) and synthetic four-tank control/verification studies.
2. **System Portability:** Apply `normalform_toolkit` out-of-the-box — in under 40 lines of code — to a second nonlinear system: the Section 19.2 worked example from Prof. Andrea Bisoffi's *Nonlinear Control Systems* lecture notes (Politecnico di Milano) **[N1, Sec. 19.2]**:
   $$\\dot{x}_1 = a \\sin(x_2), \\qquad \\dot{x}_2 = -x_1^2 + u, \\qquad y = x_1, \\qquad \\mathcal{D}_x = \\{x \\in \\mathbb{R}^2 : |x_2| < \\pi/2\\},$$
   with exact feedback-linearizing diffeomorphism $z = T(x) = (x_1, a\\sin x_2)$ and canceling feedback $u = x_1^2 + v / (a \\cos x_2)$.
""",
        ),
        SETUP_CELL,
        (
            "code",
            """
import json

with open(root / "examples" / "reported_results.json", encoding="utf-8") as f:
    evidence = json.load(f)

print(f"Evidence Ledger Date: {evidence['date']} | Author: {evidence['author']}")
print("=" * 92)
for case in evidence["cases"]:
    print(f"[{case['id']}] {case['name']}  -->  {case['outcome']}")
    print(f"     Endpoint : {case['endpoint']}")
    print(f"     Scope    : {case['scope']}\\n")

# Visual comparison of the two real-world measured benchmarks (E2 InTaSet & E3 KUKA KR300)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))

# Left: InTaSet 2025 Measured Four-Tank (E2)
labels_e2 = ["20 s Window NRMSE", "300 s Full-Run NRMSE"]
neural_e2 = [0.506157, 1.509566]
ridge_e2 = [0.211560, 0.802846]
x = np.arange(len(labels_e2))
axes[0].bar(x - 0.18, ridge_e2, 0.34, label="Linear Ridge", color=PALETTE["navy"])
axes[0].bar(x + 0.18, neural_e2, 0.34, label="Original NormalFormAE", color=PALETTE["crimson"])
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels_e2)
axes[0].set_ylabel("Normalized RMSE (lower is better)")
axes[0].set_title("E2: Measured InTaSet 2025 Four-Tank")
axes[0].legend()

# Right: KUKA KR300 Measured Robot (E3)
labels_e3 = ["10-Step NRMSE", "Full-Run NRMSE"]
nl_ridge_e3 = [0.12599, 0.84505]
neural_e3 = [0.12369, 0.87275]
axes[1].bar(x - 0.18, nl_ridge_e3, 0.34, label="Nonlinear-Feature Ridge", color=PALETTE["navy"])
axes[1].bar(x + 0.18, neural_e3, 0.34, label="Structured Neural Residual", color=PALETTE["amber"])
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels_e3)
axes[1].set_ylabel("Normalized RMSE (lower is better)")
axes[1].set_title("E3: Measured KUKA KR300 Robot")
axes[1].legend()

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### System Portability Example: Prof. Bisoffi's Course Notes Section 19.2 Nonlinear Oscillator
To demonstrate how cleanly `normalform_toolkit` adapts to any new nonlinear system, we now run the full pipeline — data generation, leak-free baselines, `NormalFormAE` identification, and exact feedback-linearization tracking — on `FeedbackLinearizableOscillator` ($\\dot{x}_1 = 2\\sin x_2,\\; \\dot{x}_2 = -x_1^2 + u$).
""",
        ),
        (
            "code",
            """
import torch
from normalform_toolkit import (
    FeedbackLinearizableOscillator,
    NormalFormAE,
    evaluate_horizons,
    fit_autoencoder,
    fit_scaler,
    generate_oscillator_trajectory,
    make_transitions,
    select_ridge_model,
    simulate_closed_loop,
)

torch.set_num_threads(2)
osc = FeedbackLinearizableOscillator(a=2.0)

# 1. Generate independent trajectories strictly inside D_x = {|x2| < pi/2}
osc_train = [generate_oscillator_trajectory(osc, seed=s, n_steps=200, dt=0.05) for s in range(1, 6)]
osc_val = [generate_oscillator_trajectory(osc, seed=s, n_steps=200, dt=0.05) for s in range(51, 54)]
osc_test = [generate_oscillator_trajectory(osc, seed=s, n_steps=200, dt=0.05) for s in range(81, 86)]

tr_o, va_o = make_transitions(osc_train), make_transitions(osc_val)
x_sc = fit_scaler(tr_o[0])
u_sc = fit_scaler(tr_o[1])

# 2. Leak-free baselines + NormalFormAE (1 internal + 1 external latent coordinate)
lin_o, _, _ = select_ridge_model(tr_o, va_o, x_sc.std, mode="linear")
nl_o, _, _ = select_ridge_model(tr_o, va_o, x_sc.std, mode="nonlinear")
ae_o = NormalFormAE(state_dim=2, input_dim=1, internal_dim=1, width=24, integrator="midpoint")
fit_autoencoder(
    ae_o,
    (x_sc.transform(tr_o[0]), u_sc.transform(tr_o[1]), x_sc.transform(tr_o[2])),
    (x_sc.transform(va_o[0]), u_sc.transform(va_o[1]), x_sc.transform(va_o[2])),
    dt=0.05, epochs=100, learning_rate=3e-3, seed=5,
)

for name, fn in [
    ("Linear Ridge", lin_o.step),
    ("Nonlinear Ridge", nl_o.step),
    ("NormalFormAE", lambda x, u: ae_o.step_numpy(x, u, 0.05, x_sc, u_sc)),
]:
    ev = evaluate_horizons(fn, osc_test, x_sc.std, horizons=(1, 10))
    print(f"{name:18s} | 1-step NRMSE = {ev['1_step_pooled_nrmse']:.5f} | 10-step NRMSE = {ev['10_step_pooled_nrmse']:.5f}")

# 3. Exact Feedback-Linearization Tracking Controller from Course Notes Sec. 19.2.3
#    z1 = x1, z2 = a*sin(x2),  u = x1^2 + v / (a*cos(x2)) with pole-placed v = -k1*(z1 - r) - k2*z2
t_sim = np.arange(160) * 0.05
refs_osc = np.where(t_sim < 2.0, 0.0, 0.85)[:, None]

def fbl_osc_policy(x, _y, ref, _dt):
    z = osc.encode(x)
    v = -6.0 * (z[0] - ref[0]) - 4.9 * z[1]
    u = osc.feedback_linearizing_input(x, float(v))
    return u, bool(np.any((u <= osc.u_min) | (u >= osc.u_max)))

cl = simulate_closed_loop(osc.rhs, osc.output, fbl_osc_policy, np.array([-0.6, 0.4]), refs_osc, dt=0.05)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
axes[0].step(t_sim + 0.05, refs_osc[:, 0], where="post", color="black", ls="--", label="Reference $r(t)$")
axes[0].plot(cl["time"], cl["outputs"][:, 0], color=PALETTE["navy"], label="Output $y = x_1$")
axes[0].plot(cl["time"], cl["states"][:, 1], color=PALETTE["teal"], ls="-.", label=r"State $x_2$ (must stay $|x_2| < \\pi/2$)")
axes[0].axhline(np.pi / 2, color=PALETTE["crimson"], ls=":", label=r"$\\pm \\pi/2$ singularity")
axes[0].axhline(-np.pi / 2, color=PALETTE["crimson"], ls=":")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("State (rad)")
axes[0].set_title("Sec. 19.2 Oscillator: Exact Feedback-Linearization Tracking")
axes[0].legend(fontsize=8.2)

z_traj = np.array([osc.encode(x) for x in cl["states"]])
axes[1].plot(cl["states"][:, 0], cl["states"][:, 1], color=PALETTE["amber"], label="Original $(x_1, x_2)$")
axes[1].plot(z_traj[:, 0], z_traj[:, 1], color=PALETTE["navy"], label=r"Linearized $z = (x_1, a\\sin x_2)$")
axes[1].scatter([0.85], [0.0], color=PALETTE["crimson"], s=70, zorder=4, label="Target equilibrium")
axes[1].set_xlabel("$x_1$ / $z_1$")
axes[1].set_ylabel("$x_2$ / $z_2$")
axes[1].set_title("Phase Portrait: Physical vs. Normal-Form Coordinates")
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.show()
""",
        ),
        (
            "md",
            """
### Where to Go Next
To apply this toolbox to your own physical plant or research benchmark:
1. Copy [`NEW_SYSTEM_TEMPLATE.md`](../NEW_SYSTEM_TEMPLATE.md) and freeze your system & split protocol before inspecting test data.
2. Subclass `NonlinearSystem` (or load your arrays into `Trajectory(x, u, dt)`).
3. Run notebooks `00` through `06` in order, keeping geometric audits, forecast benchmarks, closed-loop trials, and conditional verification cleanly separated!
""",
        ),
    ],
)

print(f"Generated {len(list(OUT.glob('*.ipynb')))} notebooks in {OUT}")
