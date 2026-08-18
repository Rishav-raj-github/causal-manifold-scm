# CausalManifold-SCM: Non-Linear Continuous DAG Discovery, Double Machine Learning & Conformalized Counterfactual Bounds

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Rigorous Mathematics](https://img.shields.io/badge/Theory-Neyman--Orthogonal%20%7C%20NOTEARS-green.svg)](#)

A mathematically rigorous, enterprise-grade causal discovery and non-parametric causal inference engine implemented from first principles.

---

## Key Mathematical Foundations

```mermaid
graph TD
    A[Observational Manifold X] --> B[Augmented Lagrangian NOTEARS]
    B -->|h W = Tr exp W o W - d = 0| C[Identifiable DAG Structure W*]
    C --> D[Structural Causal Model M]
    D --> E[Pearlian do-Interventions]
    D --> F[Abduction-Action Counterfactuals]
    A --> G[Double Machine Learning CATE]
    G -->|Neyman Orthogonal Scores| H[Root-N Asymptotic Normality]
    H --> I[Conformal Prediction Bands]
    I -->|P Y in C X >= 1 - alpha| J[Finite-Sample Valid Bounds]
```

### 1. Continuous Characterization of Acyclicity
For a weighted adjacency matrix $W \in \mathbb{R}^{d \times d}$, graph acyclicity is enforced via the smooth equality constraint:
$$h(W) = \text{Tr}\left(\exp(W \odot W)\right) - d = 0$$
with analytical gradient:
$$\nabla_W h(W) = 2 (\exp(W \odot W))^T \odot W$$

The non-convex constrained objective is optimized via the Augmented Lagrangian:
$$\min_W \frac{1}{2n}\|X - XW\|_F^2 + \lambda \|W\|_1 + \alpha h(W) + \frac{\rho}{2}(h(W))^2$$

### 2. Double Machine Learning (DML)
To eliminate first-order regularization bias in high dimensions, DML solves the Neyman-orthogonal score:
$$\psi(W; \theta_0, \eta_0) = \left( (Y - \hat{\ell}(X)) - \theta_0 (D - \hat{m}(X)) \right) (D - \hat{m}(X)) = 0$$
granting root-$N$ asymptotic normality:
$$\sqrt{N}(\hat{\theta} - \theta_0) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$$

### 3. Conformalized Counterfactual Bounds
Finite-sample, distribution-free valid confidence intervals:
$$P\left( Y(1) \in \left[ \hat{\mu}(x) - \hat{q}_{1-\alpha}, \hat{\mu}(x) + \hat{q}_{1-\alpha} \right] \right) \ge 1 - \alpha$$

---

## Quickstart & Installation

```bash
pip install -e .
python -m causal_manifold.cli_pipeline
```

### Running Tests
```bash
pytest tests/
```
