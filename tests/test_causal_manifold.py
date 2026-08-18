"""
Unit and Integration Tests for CausalManifold-SCM.
"""

import numpy as np
import pytest

from causal_manifold.dag_optimizer import NOTEARSOptimizer
from causal_manifold.structural_equations import StructuralCausalModel, NoiseDistribution
from causal_manifold.double_ml import DoubleMachineLearningCATE
from causal_manifold.conformal import ConformalCounterfactualEngine
from causal_manifold.graph_metrics import compute_graph_metrics
from causal_manifold.synthetic_generators import generate_erdos_renyi_dag, simulate_linear_sem


def test_acyclicity_constraint_mathematics():
    # An empty matrix or DAG has h(W) == 0
    d = 4
    W_dag = np.array([
        [0.0, 1.2, 0.0, 0.5],
        [0.0, 0.0, 0.8, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 0.0, 0.0]
    ])
    h, grad = NOTEARSOptimizer.compute_acyclicity_constraint(W_dag)
    assert abs(h) < 1e-10
    assert grad.shape == (4, 4)

    # A cyclic matrix has h(W) > 0
    W_cyclic = np.array([
        [0.0, 1.0],
        [1.0, 0.0]
    ])
    h_cyc, _ = NOTEARSOptimizer.compute_acyclicity_constraint(W_cyclic)
    assert h_cyc > 0.0


def test_notears_optimizer_convergence():
    B_true, W_true = generate_erdos_renyi_dag(num_nodes=4, edge_prob=0.4, random_state=123)
    X = simulate_linear_sem(W_true, n_samples=500, random_state=123)
    
    optimizer = NOTEARSOptimizer(max_iter=50, inner_iter=80, lambda_l1=0.01)
    result = optimizer.fit(X, threshold=0.2)
    
    assert result.acyclicity_score < 1e-3
    assert result.topological_order is not None
    assert len(result.topological_order) == 4


def test_structural_causal_model_intervention():
    scm = StructuralCausalModel(num_nodes=2)
    scm.add_mechanism(0, parents=[], func=lambda pa, u: u)
    scm.add_mechanism(1, parents=[0], func=lambda pa, u: 2.0 * pa[:, 0] + u)

    # Observational
    V, U = scm.sample_observational(100)
    assert V.shape == (100, 2)
    
    # Interventional do(X0 = 5.0)
    V_do = scm.sample_interventional(50, interventions={0: 5.0})
    assert np.allclose(V_do[:, 0], 5.0)
    # E[X1 | do(X0=5)] = 2 * 5 + 0 = 10
    assert abs(np.mean(V_do[:, 1]) - 10.0) < 0.5


def test_double_machine_learning():
    rng = np.random.RandomState(42)
    n = 600
    X = rng.normal(0, 1, size=(n, 4))
    D = 0.8 * X[:, 0] + rng.normal(0, 0.5, size=n)
    true_theta = 3.1415
    Y = true_theta * D + 1.2 * X[:, 1] + rng.normal(0, 0.5, size=n)

    dml = DoubleMachineLearningCATE(n_splits=3, random_state=42)
    est = dml.fit(X, D, Y)

    assert abs(est.theta - true_theta) < 0.25
    assert est.p_value < 1e-4
    assert est.ci_lower <= true_theta <= est.ci_upper


def test_conformal_counterfactual_coverage():
    rng = np.random.RandomState(42)
    n = 500
    X = rng.normal(0, 1, size=(n, 3))
    Y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0, 0.3, size=n)

    engine = ConformalCounterfactualEngine(alpha=0.10, random_state=42)
    engine.fit_and_calibrate(X, Y)
    
    X_test = rng.normal(0, 1, size=(200, 3))
    Y_test = 2.0 * X_test[:, 0] - 1.5 * X_test[:, 1] + rng.normal(0, 0.3, size=200)
    
    bands = engine.predict_intervals(X_test)
    cov = engine.empirical_coverage(Y_test, bands)
    # Empirical coverage should be approximately >= 1 - alpha (0.90)
    assert cov >= 0.85
