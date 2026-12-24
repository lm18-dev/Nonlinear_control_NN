# Theoretical Development: Nonlinear Normal Forms, Contracting Neural Dynamics, and Conditional Stability

> **Author:** Luca Montiglio — Mathematical Engineering, Politecnico di Milano
> **Companion PDF:** [`dissertation/verified_nonlinear_normal_forms.pdf`](../dissertation/verified_nonlinear_normal_forms.pdf)

This document develops the mathematical foundations uniting **differential-geometric nonlinear control** (following **Prof. Andrea Bisoffi's** *Nonlinear Control Systems* lecture notes at Politecnico di Milano alongside Isidori, Khalil, Sastry, Slotine & Li, and Lohmiller & Slotine) with **physics-informed deep learning** (invertible coupling diffeomorphisms, Lipschitz-bounded contracting neural vector fields, and multi-step numerical integration).

---

## 1. Geometric Nonlinear Control Foundations

Consider a smooth, fully observed, input-affine continuous-time plant on an open domain $\mathcal{X} \subset \mathbb{R}^n$:

$$\dot{x} = f_p(x) + G_p(x)\,u + w, \qquad y = h(x) \in \mathbb{R}^m, \qquad x \in \mathcal{X}, \quad u \in \mathcal{U} \subset \mathbb{R}^m, \tag{1}$$

where $p \in \mathcal{P}$ denotes constant uncertain plant parameters, $G_p(x) = [g_1(x), \dots, g_m(x)]$, and $w(t)$ captures unmodeled disturbances.

### 1.1 Lie Derivatives, Relative Degree, and the Byrnes–Isidori Normal Form

For a smooth scalar function $\lambda : \mathcal{X} \to \mathbb{R}$ and vector field $f : \mathcal{X} \to \mathbb{R}^n$, the **Lie derivative** is $L_f \lambda(x) = D\lambda(x)\,f(x)$, with recursive powers $L_f^k \lambda = L_f(L_f^{k-1}\lambda)$ and $L_f^0 \lambda = \lambda$ *(Course Notes [N1, Sec. 2]; Isidori [B1, Ch. 1]; Khalil [B2, Sec. 13.2])*.

- **SISO case ($m=1$):** System (1) has **relative degree** $\rho \in \{1, \dots, n\}$ on $\mathcal{U}_0 \subset \mathcal{X}$ if $L_g L_f^k h(x) = 0$ for all $0 \le k < \rho - 1$ and $b(x) := L_g L_f^{\rho-1} h(x) \neq 0$ on $\mathcal{U}_0$ *(Course Notes [N1, Secs. 3–4])*.
- **MIMO case ($m \ge 1$):** System (1) has **vector relative degree** $(r_1, \dots, r_m)$ at $x_0$ if $L_{g_j} L_f^k h_i(x) = 0$ for all $k < r_i - 1$, $1 \le i,j \le m$, and the $m \times m$ **decoupling matrix**

$$B(x) = \begin{bmatrix} L_{g_1} L_f^{r_1 - 1} h_1(x) & \cdots & L_{g_m} L_f^{r_1 - 1} h_1(x) \\ \vdots & \ddots & \vdots \\ L_{g_1} L_f^{r_m - 1} h_m(x) & \cdots & L_{g_m} L_f^{r_m - 1} h_m(x) \end{bmatrix} \tag{2}$$

is nonsingular in a neighborhood of $x_0$ *(Isidori [B1, Sec. 5.1]; Sastry [B3, Ch. 9])*.

When $r := n - \sum_{i=1}^m r_i > 0$, one seeks a local diffeomorphism $z = T(x) = (\eta, \xi) \in \mathbb{R}^r \times \mathbb{R}^{n-r}$ where $\xi$ collects the output derivatives and $\eta = \phi(x)$ completes the coordinate system while annihilating the input distribution:

$$DT(x)\,f_p(x) = \begin{bmatrix} q_p(T(x)) \\ a_p(T(x)) \end{bmatrix}, \qquad DT(x)\,G_p(x) = \begin{bmatrix} 0_{r \times m} \\ B_p(T(x)) \end{bmatrix}, \qquad \det DT(x) \neq 0. \tag{3}$$

### 1.2 Frobenius Involutivity and Existence of Input-Annihilating Coordinates

For SISO systems ($m=1$), the 1D distribution $\operatorname{span}\{g\}$ is automatically involutive, so local solutions $\phi$ to $D\phi(x)\,g(x) = 0$ always exist *(Course Notes [N1, Secs. 6.2, 18.3])*. For **MIMO** systems ($m \ge 2$), existence of $r$ independent invariants $\phi$ satisfying $D\phi(x)\,G(x) = 0$ is **not automatic**: by **Frobenius' Theorem** *(Course Notes [N1, Secs. 18–19]; Isidori [B1, Thm. 1.4.1]; Nijmeijer & van der Schaft [B5, Ch. 2])*, the constant-rank input distribution $\Delta(x) = \operatorname{span}\{g_1(x), \dots, g_m(x)\}$ admits local annihilating coordinates if and only if $\Delta$ is **involutive**, i.e., every Lie bracket satisfies

$$[g_i, g_j](x) := \frac{\partial g_j}{\partial x}(x)\,g_i(x) - \frac{\partial g_i}{\partial x}(x)\,g_j(x) \in \Delta(x) \qquad \forall\, i, j \in \{1, \dots, m\}. \tag{4}$$

- **Negative witness (implemented in `02_normal_form_geometry_and_obstruction.ipynb`):** For $g_1(x) = (1, 0, x_2)^T$ and $g_2(x) = (0, 1, 0)^T$, $[g_1, g_2](x) = (0, 0, -1)^T \notin \operatorname{span}\{g_1, g_2\}$ at $x_2 = 0$, proving no input-invariant internal coordinate $\phi(x)$ exists.
- **Global vs. local diffeomorphisms:** Nonsingularity of $DT(x)$ everywhere implies only a *local* diffeomorphism; global invertibility additionally requires $T$ to be **proper** ($\lVert T(x) \rVert \to \infty$ as $\lVert x \rVert \to \infty$, Hadamard's global inverse function theorem; *Course Notes [N1, Sec. 14]*).

### 1.3 Zero Dynamics, Minimum Phase, Cascade Stability, and Stabilization Paradigms

Setting $\xi \equiv 0$ defines the **zero-output manifold** $Z^* = \{x \in \mathcal{X} : \xi(x) = 0\}$, maintained by the equivalent control $u^*(x) = -B(x)^{-1}a(x)$, and restricts (3) to the **zero dynamics** *(Course Notes [N1, Secs. 10, 16]; Isidori [B1, Sec. 4.3])*:

$$\dot{\eta} = q_p(\eta, 0). \tag{5}$$

The system is **locally minimum phase** if the relevant equilibrium of (5) is asymptotically stable. Crucially, as emphasized in *Course Notes [N2, Secs. 4–8]* and *Khalil [B2, Ch. 13]*:
1. **Partial feedback linearization yields a cascade** $(\eta, \xi)$: even when $\dot{\xi} = A_c \xi$ is globally exponentially stable and $\dot{\eta} = q(\eta, 0)$ is globally asymptotically stable, the interconnected system can suffer from the **peaking phenomenon** and **finite escape time** *(Course Notes [N2, Ex. 9.7–9.8]; Sastry [B3, Sec. 9.5])*. Global or regional cascade stability requires **input-to-state stability (ISS)** of the internal subsystem with respect to $\xi$ *(Sontag [P4]; Khalil [B2, Sec. 4.9])*.
2. **Matched vs. unmatched uncertainty:** Exact cancellation $u = B^{-1}(v - a)$ is brittle under unmatched perturbations and coordinate-domain boundaries *(Course Notes [N2, Secs. 4–5])*. Complementary nonlinear stabilization paradigms—**passivity & energy shaping** *(Course Notes [N2, Secs. 9–11, Ex. 9.15])*, **recursive backstepping** *(Course Notes [N2, Secs. 13–16]; [N3])*, and **Control Lyapunov Functions / Sontag's universal formula** *(Course Notes [N2, Sec. 17]; Sontag [P3])*—motivate why our verification framework insists on explicit Lyapunov/energy and residual bounds rather than naive model inversion.

---

## 2. Deep Learning Formulations & Inductive Biases

### 2.1 Unconstrained Autoencoder Surrogate & Proposition 1 (Local Invertibility)

In the initial MIMO prototype *(Montiglio [N4])*, an encoder $T_\theta : \mathbb{R}^n \to \mathbb{R}^n$ and decoder $D_\theta : \mathbb{R}^n \to \mathbb{R}^n$ approximate the coordinate map and its inverse while latent networks $(q_\theta, a_\theta, B_\theta)$ model the normal-form vector field. Unlike dimensionality-reducing autoencoders *(Goodfellow et al. [B6, Ch. 14])*, the latent dimension equals $n$.

> **Proposition 1 (Reconstruction-Cycle Derivative Bound for Local Invertibility [N4, Prop. 1]).**
> Let $T, D : \mathcal{U} \subset \mathbb{R}^n \to \mathbb{R}^n$ be $C^1$ maps. If
> $$\lVert J_D(T(x))\,J_T(x) - I \rVert_2 \le \varepsilon < 1 \qquad \forall x \in \mathcal{U}, \tag{6}$$
> then $J_T(x)$ is nonsingular throughout $\mathcal{U}$ with explicit minimum singular-value lower bound
> $$\sigma_{\min}(J_T(x)) \ge \frac{1 - \varepsilon}{\lVert J_D(T(x)) \rVert_2} > 0, \tag{7}$$
> so $T$ is a local diffeomorphism on $\mathcal{U}$.

*Proof.* For any unit vector $w \in \mathbb{R}^n$, reverse triangle inequality gives $1 - \varepsilon \le \lVert J_D(T(x)) J_T(x) w \rVert_2 \le \lVert J_D(T(x)) \rVert_2 \lVert J_T(x) w \rVert_2$. Taking the infimum over $\lVert w \rVert_2 = 1$ yields (7), and the Inverse Function Theorem concludes. $\blacksquare$

**Critical Pitfall:** Small pointwise reconstruction error $\lVert D_\theta(T_\theta(x_i)) - x_i \rVert_2$ on training samples does **not** certify (6) on $\mathcal{U}$, nor does it guarantee physical input annihilation $D\eta_\theta(x)G_p(x) = 0$.

### 2.2 Exact Diffeomorphic Encoders via Invertible Coupling Layers

To eliminate reconstruction drift and guarantee global invertibility by architecture, `StructuredNormalFormNet` composes a physical or probe-estimated linear shear $S$ with RealNVP-style **additive coupling blocks** *(Dinh et al. [P6])* acting on internal coordinates conditioned on the physical output $\xi$:

$$\eta_a' = \eta_a + s_1(\eta_b, \xi), \qquad \eta_b' = \eta_b, \qquad \eta_b'' = \eta_b' + s_2(\eta_a', \xi), \qquad \eta_a'' = \eta_a'. \tag{8}$$

Each block has lower- or upper-triangular Jacobian with unit diagonal, hence:
- **Exact closed-form inverse** (machine-precision zero reconstruction error, $\varepsilon \equiv 0$ in Prop. 1);
- **Exact unit Jacobian determinant** $\det(D\Phi_{\text{couple}}) \equiv 1$ everywhere on $\mathbb{R}^n$ (globally proper diffeomorphism).

### 2.3 Nonaffine Contracting Internal Dynamics (Proposition 2)

Inspired by **contraction analysis** *(Lohmiller & Slotine [P2])* and **neural contracting dynamics** *(Jaffe et al. [P8]; Revay et al. [P9])*, `ContractingInternal` parameterizes a nonaffine internal vector field with a built-in contraction rate:

$$q_\theta(\eta, \xi) = -K\,d + c\,\lambda_{\min}(K)\,\bar{V}\big[\tanh(\bar{W}d + b(\xi)) - \tanh(b(\xi))\big], \qquad d := \eta - r(\xi), \tag{9}$$

where $K = K^T \succ 0$, $0 < c < 1$, and $\bar{M} := M / \big(1 + \sqrt{\lVert M \rVert_F^2 + 10^{-8}}\big)$ enforces strict operator-norm bounds $\lVert \bar{V} \rVert_2 < 1$ and $\lVert \bar{W} \rVert_2 < 1$ (cf. spectral/Lipschitz normalization, *Miyato et al. [P7]*).

> **Proposition 2 (Global Fixed-Output Contraction & Continuous Error Tube).**
> Assume $K \succeq k_0 I$ with $k_0 = \lambda_{\min}(K) > 0$. For any fixed $\xi$, the symmetric Jacobian satisfies
> $$\operatorname{sym}(D_\eta q_\theta(\eta, \xi)) := \tfrac{1}{2}\big(D_\eta q_\theta + D_\eta q_\theta^T\big) \preceq -(1 - c)\,k_0\,I =: -\alpha\,I \qquad \forall \eta \in \mathbb{R}^r. \tag{10}$$
> Consequently, $\eta = r(\xi)$ is the unique globally exponentially stable equilibrium at fixed $\xi$. Moreover, if a physical transformed trajectory obeys $\dot{\eta}_{\text{true}} = q_\theta(\eta_{\text{true}}, \xi(t)) + \Delta(t)$ with uniform residual bound $\lVert \Delta(t) \rVert_2 \le \epsilon$, then under the *same* external signal $\xi(t)$:
> $$\lVert \eta_{\text{true}}(t) - \eta_{\text{model}}(t) \rVert_2 \le e^{-\alpha t}\lVert \eta_{\text{true}}(0) - \eta_{\text{model}}(0) \rVert_2 + \frac{\epsilon}{\alpha}\big(1 - e^{-\alpha t}\big). \tag{11}$$

*Proof.* Differentiating the nonlinear residual yields $D_r = c\,k_0\,\bar{V}\operatorname{diag}(\operatorname{sech}^2(\bar{W}d + b))\bar{W}$. Because $0 \le \operatorname{sech}^2(\cdot) \le 1$ and $\lVert\bar{V}\rVert_2, \lVert\bar{W}\rVert_2 < 1$, we obtain $\lVert D_r \rVert_2 \le c\,k_0$. Adding $-K$ gives (10). Integrating $D_\eta q_\theta$ along the segment connecting $\eta_{\text{true}}$ and $\eta_{\text{model}}$ yields the upper Dini derivative inequality $D^+ e \le -\alpha e + \epsilon$, and the comparison lemma *(Khalil [B2, Lemma 3.4])* gives (11). $\blacksquare$

**Physical Residual Decomposition:** For a fixed chart $T(x) = (\eta(x), \xi(x))$ and bounded input $\lVert u \rVert \le U$, the discrepancy entering (11) is

$$\Delta(t) = \underbrace{D\eta(x)f_p(x) - q_\theta(\eta, \xi)}_{\text{drift mismatch } (\le \epsilon_f)} + \underbrace{D\eta(x)G_p(x)u}_{\text{input-annihilation defect } (\le \epsilon_G U)} + \underbrace{D\eta(x)w}_{\text{disturbance } (\le \epsilon_w)}. \tag{12}$$

### 2.4 Discretization Bias & Multi-Step Training

Continuous-time neural ODE models trained with explicit Euler steps suffer systematic $O(\Delta t)$ phase/amplitude error over multi-step rollouts *(Chen et al. [P5])*. Using a **2nd-order midpoint (RK2) latent integrator** combined with a weighted one-step + multi-step rollout loss substantially reduces accumulated horizon drift (in the nominal four-tank benchmark E4, midpoint integration reduced full-state 10-step RMSE by 17.8% over linear affine ridge).

---

## 3. Exact Affine Internal Obstruction for the Quadruple Tank (Theorem 3)

For Johansson's quadruple-tank plant *(Johansson [P1])* with areas $A_i > 0$, outlets $a_i > 0$, pump gains $k_1, k_2 > 0$, and valve fractions $0 < \gamma_1, \gamma_2 < 1$, the lower-tank outputs are $\xi = (h_1, h_2)$ and the exact physical input-annihilating shear is

$$e_1 = h_3 - c_2 h_2, \quad e_2 = h_4 - c_1 h_1, \qquad c_2 = \frac{(1-\gamma_2)A_2}{\gamma_2 A_3}, \quad c_1 = \frac{(1-\gamma_1)A_1}{\gamma_1 A_4}. \tag{13}$$

With $\alpha_i = a_i\sqrt{2g}/A_i$, $\beta_3 = a_3\sqrt{2g}/A_1$, and $\beta_4 = a_4\sqrt{2g}/A_2$, the exact internal drift is

$$\begin{aligned}
q_1(e, \xi) &= -\alpha_3\sqrt{e_1 + c_2 \xi_2} - c_2\beta_4\sqrt{e_2 + c_1\xi_1} + c_2\alpha_2\sqrt{\xi_2}, \\
q_2(e, \xi) &= -c_1\beta_3\sqrt{e_1 + c_2 \xi_2} - \alpha_4\sqrt{e_2 + c_1\xi_1} + c_1\alpha_1\sqrt{\xi_1}.
\end{aligned} \tag{14}$$

> **Theorem 3 (No Common Exact Affine Internal Chart).**
> Fix any strict quadruple-tank parameters ($A_i, a_i, k_i, g > 0$, $0 < \gamma_i < 1$). There exists **no** $C^1$ local diffeomorphism $T(h) = (\eta(h), h_1, h_2)$ on any nonempty open positive-height region satisfying both $D\eta(h)\,G = 0$ and
> $$\dot{\eta} = A(\xi)\,\eta + b(\xi) \tag{15}$$
> identically throughout that region (even allowing arbitrary output-scheduled $A(\xi)$ and $b(\xi)$).

*Proof Sketch (complete proof in the LaTeX monograph).*
1. **Input-invariance reduction:** Writing $\eta = F(e, \xi)$, exact annihilation $D\eta\,G = D_\xi F\,B = 0$ with nonsingular diagonal $B$ forces $D_\xi F \equiv 0$, so $\eta = \psi(e)$ must be a single $\xi$-independent diffeomorphism on a product neighborhood.
2. **Translated-root Vandermonde independence:** Fix $\xi_1$ and pick $m$ distinct values $t_1, \dots, t_m$ of $\xi_2$. Differentiating $\sum_{j=1}^m \lambda_j q(e, (\xi_1, t_j)) = 0$ twice in $e_1$ eliminates $e_2$ and constant terms, leaving $\sum_j \lambda_j (e_1 + c_2 t_j)^{-3/2} = 0$. Taking derivatives of orders $k = 0, \dots, m-1$ at $e_1 = x_0$ produces, up to nonzero row/column factors, a **Vandermonde matrix** in the distinct nodes $(x_0 + c_2 t_j)^{-1}$, forcing $\lambda_1 = \dots = \lambda_m = 0$.
3. **Dimension contradiction:** Pushforward by $\psi$ is an invertible linear operator on vector fields. Affine vector fields on $\mathbb{R}^2$ have real dimension $2^2 + 2 = 6$ *(cf. Lie–Scheffers decomposition, Cariñena et al. [P10])*. Choosing $m = 7$ yields seven linearly independent pushforwards inside a 6D space — contradiction. $\blacksquare$

**Quantitative Finite-Grid Diagnostic (Eckart–Young):** Stacking $q(e_i, \xi_j)$ across common internal points $e_i$ and output samples $\xi_j$ forms a matrix $Q$. Any common-chart affine model $\widehat{Q}$ has $\operatorname{rank}(\widehat{Q}) \le 6$, yielding the lower bound $\lVert Q - \widehat{Q} \rVert_F \ge \big(\sum_{j > 6} \sigma_j(Q)^2\big)^{1/2}$.

### 3.1 Exact Physical Zero-Dynamics Lyapunov Potential (Minimum-Phase Regime)

When $\gamma_1 + \gamma_2 > 1$, the outflow coupling matrix $C = \begin{bmatrix} 1/A_3 & c_2/A_2 \\ c_1/A_1 & 1/A_4 \end{bmatrix}$ has $\det C = \frac{\gamma_1 + \gamma_2 - 1}{\gamma_1 \gamma_2 A_3 A_4} > 0$, and with $P = \operatorname{diag}(C_{21}, C_{12})$, $PC$ is symmetric positive definite. For any admissible fixed output $\xi$ with positive upper equilibrium $H^*(\xi) = (h_3^*, h_4^*)$, the exact storage potential

$$V(H; H^*) = \sum_{i=3,4} P_{ii} \int_{H_i^*}^{H_i} \big(F_i(s) - F_i(H_i^*)\big)\,ds \tag{16}$$

satisfies $\dot{V} = -(F(H) - F(H^*))^T (PC) (F(H) - F(H^*)) < 0$ for all $H \neq H^*$, certifying exponential convergence inside the positive-height sublevel $V < V_{\text{boundary}} := \min_i P_{ii} F_i(H_i^*) H_i^* / 3$. When $\xi(t)$ moves, differentiating the moving equilibrium yields the ISS-type estimate $\dot{V} \le -\frac{\lambda}{2}\lVert \Delta F \rVert^2 + \frac{\beta^2}{2\lambda}\lVert \dot{\xi} \rVert^2$.

---

## 4. Conditional Sampled-Loop Stability & Coordinate Conjugacy

Real controllers operate in **sample-and-hold** with saturation and integrator memory. Let $X = (x, z_{\text{int}})$ be the augmented state and $F_{p,r}$ the *exact* one-sample closed-loop map (integrating the continuous ODE over $[0, \Delta t]$ under the clipped held command and updating $z_{\text{int}}$ with anti-windup). For an invertible chart $S_{p,r}$ and $P \succ 0$, define $d_{p,r}(X, X^*) = \lVert S_{p,r}(X) - S_{p,r}(X^*) \rVert_P$.

> **Theorem 4 (Residual-Aware Sampled Regional Stability).**
> Suppose uniformly over $(p, r) \in \mathcal{S}$ and all $X$ with $d_{p,r}(X, X^*_{p,r}) \le R$:
> 1. $S_{p,r}$ and its inverse are well defined on the domain;
> 2. The actual sampled map obeys $d_{p,r}(F_{p,r}(X), X^*_{p,r}) \le \rho\,d_{p,r}(X, X^*_{p,r}) + \epsilon$ with uniform $\rho \in [0, 1)$ and $\epsilon \ge 0$;
> 3. The $R$-sublevel lies in the physical domain and respects state/actuator bounds throughout every hold interval $[0, \Delta t]$.
>
> If $\epsilon \le (1 - \rho)R$, then the $R$-sublevel is **forward invariant** and every trajectory satisfies
> $$d_{p,r}(X_k, X^*_{p,r}) \le \rho^k d_{p,r}(X_0, X^*_{p,r}) + \epsilon\,\frac{1 - \rho^k}{1 - \rho}, \tag{17}$$
> converging to the ultimate tube of radius $\epsilon / (1 - \rho)$ (and exponentially to $X^*_{p,r}$ when $\epsilon = 0$).

### 4.1 Coordinate Conjugacy Is Not Controller Improvement

If a controller issues the *same* physical command $u(X)$ regardless of the internal chart, then transforming coordinates via any invertible map $S_p$ yields the conjugate map $\widetilde{F}_{p,r} = S_p \circ F_{p,r} \circ S_p^{-1}$. Pulling back a physical quadratic metric $P$ via

$$P_z = S_p^{-T} P\, S_p^{-1} \tag{18}$$

preserves norms identically ($\lVert S_p(X - X^*) \rVert_{P_z} \equiv \lVert X - X^* \rVert_P$) and therefore certifies the **exact same physical region**. Consequently, a learned chart can provide a genuine scientific advantage only if either (a) it actively enters the control/observer law and beats a matched analytical baseline, or (b) it enlarges the certified region or lowers computational cost within a *restricted* certificate class.

---

## 5. Annotated Bibliography

### Course Lecture Notes (Prof. Andrea Bisoffi) & Project Foundation
- **[N1]** A. Bisoffi, *Special Nonlinear Forms and Relative Degree*, Lecture Notes based on Blackboard Session, *Nonlinear Control Systems* course, Politecnico di Milano, December 4, 2025. *(Lie derivatives Sec. 2; relative degree Sec. 3; normal form Secs. 6–7; zero dynamics & minimum phase Sec. 10; global diffeomorphisms Sec. 14; zero-output manifold Sec. 16; Lie brackets, distributions & involutivity Sec. 18; Feedback Linearization Theorem & worked oscillator example Sec. 19.)*
- **[N2]** A. Bisoffi, *Nonlinear Control: State-Feedback Stabilization (Lectures 23–25) + Detailed Hand Derivations*, *Nonlinear Control Systems* course notes, Politecnico di Milano. *(Local/regional/semiglobal/global stabilization Secs. 1–3; coordinate-domain RoA & matched robustness Secs. 4–5; partial feedback linearization, peaking & finite escape Secs. 6–8, Ex. 9.7–9.8; passivity & robot energy shaping Secs. 9–11, Ex. 9.14–9.15; recursive backstepping Secs. 13–16; CLFs & Sontag's universal formula Sec. 17.)*
- **[N3]** A. Bisoffi, *Feedback Linearization for Backstepping — Worked Example*, WeBeep Course Handout, *Nonlinear Control Systems*, Politecnico di Milano. *(Analytic coordinate construction and global invertibility verification.)*
- **[N4]** L. Montiglio, *Learning Normal-Form Coordinates for Nonlinear MIMO Control: An Autoencoder Approach to Coordinate Transformation and Structured Dynamics*, Project Report, Mathematical Engineering, Politecnico di Milano, October 2026. *(Proposition 1 derivative-cycle invertibility bound and initial MIMO autoencoder prototype.)*

### Nonlinear Control Textbooks
- **[B1]** A. Isidori, *Nonlinear Control Systems*, 3rd ed., Springer-Verlag, 1995.
- **[B2]** H. K. Khalil, *Nonlinear Systems*, 3rd ed., Prentice Hall, 2002.
- **[B3]** S. Sastry, *Nonlinear Systems: Analysis, Stability, and Control*, Springer, 1999.
- **[B4]** J.-J. E. Slotine and W. Li, *Applied Nonlinear Control*, Prentice Hall, 1991.
- **[B5]** H. Nijmeijer and A. J. van der Schaft, *Nonlinear Dynamical Control Systems*, Springer, 1990.

### Deep Learning Textbook
- **[B6]** I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*, MIT Press, 2016.

### Key Research Articles & Benchmarks
- **[P1]** K. H. Johansson, "The Quadruple-Tank Process: A Multivariable Laboratory Process with an Adjustable Zero," *IEEE Transactions on Control Systems Technology*, 8(3), 456–465, 2000.
- **[P2]** W. Lohmiller and J.-J. E. Slotine, "On Contraction Analysis for Non-Linear Systems," *Automatica*, 34(6), 683–696, 1998.
- **[P3]** E. D. Sontag, "A 'Universal' Construction of Artstein's Theorem on Nonlinear Stabilization," *Systems & Control Letters*, 13(2), 117–123, 1989.
- **[P4]** E. D. Sontag, "Input to State Stability: Basic Concepts and Results," *Nonlinear and Optimal Control Theory*, Springer LNM 1932, 163–220, 2008.
- **[P5]** R. T. Q. Chen, Y. Rubanova, J. Bettencourt, and D. Duvenaud, "Neural Ordinary Differential Equations," *NeurIPS*, 2018.
- **[P6]** L. Dinh, J. Sohl-Dickstein, and S. Bengio, "Density Estimation using Real NVP," *ICLR*, 2017.
- **[P7]** T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida, "Spectral Normalization for Generative Adversarial Networks," *ICLR*, 2018.
- **[P8]** J. Jaffe, A. Davydov, A. Jadbabaie, and F. Bullo, "Learning Neural Contracting Dynamics: Extended Linearization and Global Guarantees," *NeurIPS*, 2024.
- **[P9]** M. Revay, R. Wang, and I. R. Manchester, "Recurrent Equilibrium Networks: Flexible Dynamic Models with Guaranteed Stability and Robustness," *IEEE Transactions on Automatic Control*, 69(5), 2855–2870, 2024.
- **[P10]** J. F. Cariñena, J. Grabowski, and G. Marmo, "Lie–Scheffers Systems: A Geometric Approach," arXiv:math-ph/0610013, 2007; J. F. Cariñena and J. de Lucas, *Dissertationes Mathematicae*, 479, 2011.
- **[P11]** S. A. Putri et al., "InTaSet: A Benchmark Dataset for Data-Driven System Identification and Fault Detection in an Interconnected Water System," Zenodo, 2025, doi:10.5281/zenodo.17652851.
- **[P12]** J. Weigand, J. Götz, J. Ulmen, and M. Ruskowski, "Dataset and Baseline for an Industrial Robot Identification Benchmark," 2022, doi:10.26204/data/5.
