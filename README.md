# 40PT1: 2D Drone Trajectory Optimisation

> **Numerical Project in Python** — Minimum-energy 2D drone path planning under velocity bounds and circular obstacle avoidance using **CVXPY**, **SciPy (SLSQP)**, and **Sequential Convex Programming (SCP)**.

📄 **[Read the Full Technical Report (PDF)](./Gtari_Project_Final.pdf)**

---

## Overview

This repository contains the implementation and numerical analysis for the **40PT1** optimization project at **ENSTA** (supervised by Andrea Simonetto). The objective is to compute an optimal discrete trajectory $P = (p_0, p_1, \dots, p_N) \in \mathbb{R}^{(N+1) \times 2}$ ($N = 40$) connecting a start point $p_0 = (0, 0)^T$ to a target destination $p_N = (10, 8)^T$ while minimizing total kinetic energy:

$$\min_{p_0, \dots, p_N} \sum_{k=0}^{N-1} \Vert{}p_{k+1} - p_k\Vert{}_2^2$$

The project progresses from convex quadratic programming to nonconvex collision avoidance, comparing direct nonlinear optimization (**SLSQP**) against iterative convexification (**SCP + CVXPY**).

---

## Project Structure & Methodology

1. **Solver Benchmarking on Box-Constrained Least Squares (Questions 1–3)**
   * Evaluates scalability and accuracy of **CVXPY** vs. **SciPy `SLSQP`** on $\min_{0 \le x \le 1} \frac{1}{2}\Vert{}Ax - b\Vert{}_2^2$ for dimensions scaling from $(n, m) = (20, 30)$ to $(200, 300)$.
   * Demonstrates a **~7× speedup** for CVXPY ($0.143\text{ s}$ vs. $0.99\text{ s}$ at $(200, 300)$) by exploiting quadratic/conic structure.

2. **Convex Trajectory Planning & Velocity Bounds (Questions 4–5)**
   * **Unconstrained-velocity baseline:** Recovers a uniform straight-line trajectory ($\Delta p = (0.25, 0.20)^T$) with optimal energy $J^* = 4.1000$, proved via first-order KKT conditions.
   * **Velocity constraint ($\Vert{}p_{k+1} - p_k\Vert{}_2 \le v_{\max}$):** Establishes the analytical feasibility threshold $v_{\text{crit}} = \frac{\sqrt{164}}{40} \approx 0.3202$, verifying infeasibility for $v_{\max} \in \{0.2, 0.3\}$ and active/inactive regimes for $v_{\max} \in \{0.4, 0.6, 0.8, 1.0\}$.

3. **Nonconvex Obstacle Avoidance: SLSQP vs. SCP (Questions 6–8)**
   * Models circular obstacles $\Vert{}p_k - c_i\Vert{}_2 \ge r_i + d$ ($d = 0.3$) in single-obstacle ($c_1=(4, 3.5)^T, r_1=1.5$) and two-obstacle ($c_2=(7, 5.5)^T, r_2=1.2$) environments.
   * **Direct Nonconvex Approach:** Solved via `scipy.optimize.minimize(..., method='SLSQP')`.
   * **Sequential Convex Programming (SCP):** Iteratively linearizes the Euclidean distance around the current iterate $p_k^j$ and solves each convex subproblem with **CVXPY** until $\max_k \Vert{}p_k^{j+1} - p_k^j\Vert{}_2 \le 10^{-5}$.

4. **Trust-Region SCP & Sensitivity Analysis (Questions 9–10)**
   * Augments SCP with a local trust-region constraint $\Vert{}p_k - p_k^j\Vert{}_2 \le \Delta$ ($\Delta \in [0.0, 1.0]$), identifying infeasibility for overly tight radii ($\Delta \le 0.2$) and damped convergence for $\Delta \ge 0.3$.
   * Benchmarks **SLSQP** vs. **SCP + CVXPY** across four initializations (*Straight line*, *Upper detour*, *Lower detour*, and *Noisy path*) to analyze local minima, runtime, and robustness.

---

## Key Benchmark Results (Two-Obstacle Scenario)

Comparison on the two-obstacle benchmark ($N = 40$, $v_{\max} = 1.0$, $d = 0.3$) across different initial trajectories:

| Initialization | Method | Converged | Final Energy $J^*$ | Iterations | Runtime (s) | Min Obstacle Dist. $(d_1, d_2)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Straight line** | SLSQP | Yes | `5.3894` | 70 | 0.4224 | `(1.8000, 1.5000)` |
| **Straight line** | SCP + CVXPY | Yes | `5.3894` | 37 | 0.4538 | `(1.8000, 1.5000)` |
| **Upper detour** | SLSQP | Yes | `4.5638` | 64 | 0.3784 | `(1.8000, 1.5000)` |
| **Upper detour** | SCP + CVXPY | Yes | `4.5638` | 18 | 0.2252 | `(1.8000, 1.5000)` |
| **Lower detour** | SLSQP | Yes | `4.4624` | 66 | 0.3887 | `(1.8000, 1.5000)` |
| **Lower detour** | SCP + CVXPY | Yes | `4.4624` | 16 | 0.2005 | `(1.8000, 1.5000)` |
| **Noisy path** | SLSQP | No (cap) | `7.7075` | 100 | 0.6604 | `(1.8002, 1.5002)` |
| **Noisy path** | SCP + CVXPY | No (inf.) | — | 0 | — | `(0.4682, 0.4227)` |

### Main Takeaways
* **Local Minima:** Because obstacle avoidance is nonconvex, initialization dictates the homotopy class of the solution—the **lower detour** achieves the lowest energy cost ($J^* = 4.4624$), outperforming the S-shaped path ($J^* = 5.3894$).
* **Convergence Speed:** On structured initial guesses, **SCP + CVXPY** converges in **3–4× fewer iterations** and nearly **2× faster** wall-clock time than SLSQP.
* **Robustness:** On erratic/noisy initializations, SCP fails immediately at iteration 0 due to infeasible linearization, whereas SLSQP still projects the path onto a collision-free trajectory within its iteration budget.

---

## Repository Contents

```text
├── Gtari_Project_Final.pdf    # Complete 8-page technical report & mathematical proofs
├── Gtari_Project_Final.py     # Python script reproducing all experiments, metrics & PDF figures
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
