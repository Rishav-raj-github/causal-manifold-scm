"""
End-to-end Demonstration and Benchmark CLI for CausalManifold-SCM.
"""

import numpy as np
from causal_manifold.dag_optimizer import NOTEARSOptimizer
from causal_manifold.structural_equations import StructuralCausalModel, NoiseDistribution
from causal_manifold.double_ml import DoubleMachineLearningCATE
from causal_manifold.conformal import ConformalCounterfactualEngine
from causal_manifold.graph_metrics import compute_graph_metrics
from causal_manifold.synthetic_generators import generate_erdos_renyi_dag, simulate_linear_sem


def run_benchmark_pipeline() -> None:
    print("=" * 70)
    print(">>> CAUSALMANIFOLD-SCM: RESEARCH BENCHMARK PIPELINE")
    print("=" * 70)

    # 1. Synthetic Graph Generation & Continuous NOTEARS Discovery
    print("\n[Phase 1] Continuous Constrained DAG Optimization (NOTEARS)")
    d_nodes = 5
    B_true, W_true = generate_erdos_renyi_dag(num_nodes=d_nodes, edge_prob=0.35, random_state=42)
    X = simulate_linear_sem(W_true, n_samples=1000, noise_scale=0.5, random_state=42)
    print(f"Generated Synthetic SCM: {d_nodes} nodes, {int(np.sum(B_true))} true edges.")

    optimizer = NOTEARSOptimizer(lambda_l1=0.02, max_iter=80, inner_iter=100, learning_rate=0.005)
    result = optimizer.fit(X, threshold=0.25)
    metrics = compute_graph_metrics(B_true, result.adjacency_matrix)

    print(f"  Convergence: {result.converged} (Iterations: {result.iterations})")
    print(f"  Acyclicity Constraint h(W): {result.acyclicity_score:.2e}")
    print(f"  Structural Hamming Distance (SHD): {metrics.shd}")
    print(f"  Precision: {metrics.tpr:.2f} | FDR: {metrics.fdr:.2f} | F1: {metrics.f1_score:.2f}")

    # 2. Structural Equation Modeling & Counterfactual Abduction
    print("\n[Phase 2] SCM Pearlian Counterfactual Abduction & Interventions")
    scm = StructuralCausalModel(num_nodes=3)
    scm.add_mechanism(0, parents=[], func=lambda pa, u: u, noise_dist=NoiseDistribution("gaussian", {"loc": 0, "scale": 1}))
    scm.add_mechanism(1, parents=[0], func=lambda pa, u: 1.5 * pa[:, 0] + u, noise_dist=NoiseDistribution("gaussian", {"loc": 0, "scale": 0.5}))
    scm.add_mechanism(2, parents=[0, 1], func=lambda pa, u: 0.8 * pa[:, 0] - 0.4 * pa[:, 1] + u, noise_dist=NoiseDistribution("gaussian", {"loc": 0, "scale": 0.5}))

    evidence = {0: 1.2, 1: 2.1, 2: 0.3}
    intervention = {1: 0.0} # do(X1 = 0)
    cf_result = scm.compute_counterfactual(evidence=evidence, intervention=intervention)
    print(f"  Observed Evidence: {evidence}")
    print(f"  Counterfactual under do(X1=0.0): {cf_result}")

    # 3. Double Machine Learning for Treatment Effects
    print("\n[Phase 3] Double Machine Learning (DML) Neyman-Orthogonal Estimation")
    n_dml = 800
    p_confounders = 6
    rng = np.random.RandomState(42)
    X_conf = rng.normal(0, 1, size=(n_dml, p_confounders))
    # True treatment effect theta = 2.5
    D_treat = 0.5 * X_conf[:, 0] - 0.3 * X_conf[:, 1] + rng.normal(0, 0.5, size=n_dml)
    Y_out = 2.5 * D_treat + np.sin(X_conf[:, 0]) + 0.8 * X_conf[:, 2] + rng.normal(0, 0.5, size=n_dml)

    dml = DoubleMachineLearningCATE(n_splits=4, random_state=42)
    est = dml.fit(X_conf, D_treat, Y_out)
    print(f"  True CATE: 2.500 | Estimated θ: {est.theta:.4f} ± {1.96 * est.std_error:.4f}")
    print(f"  95% CI: [{est.ci_lower:.4f}, {est.ci_upper:.4f}] | p-value: {est.p_value:.2e}")

    # 4. Conformal Counterfactual Bounds
    print("\n[Phase 4] Conformalized Counterfactual Uncertainty Bounds")
    engine = ConformalCounterfactualEngine(alpha=0.10, random_state=42)
    engine.fit_and_calibrate(X_conf, Y_out)
    bands = engine.predict_intervals(X_conf[:5])
    print(f"  Calibrated Non-Conformity Quantile (1-α=0.90): {bands.quantile_cutoff:.4f}")
    print(f"  Sample Prediction Interval: [{bands.lower_bounds[0]:.3f}, {bands.upper_bounds[0]:.3f}] for Point Pred: {bands.point_predictions[0]:.3f}")

    print("\n>>> CAUSAL PIPELINE EXECUTION COMPLETED SUCCESSFULLY.")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark_pipeline()
