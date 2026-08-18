"""
Causal Graph Metrics: Structural Hamming Distance (SHD), Precision, Recall, and F1.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GraphEvaluationMetrics:
    """Graph structure evaluation metrics against ground-truth DAG."""
    shd: int
    true_positives: int
    false_positives: int
    false_negatives: int
    reversed_edges: int
    tpr: float
    fdr: float
    f1_score: float


def compute_graph_metrics(B_true: np.ndarray, B_est: np.ndarray) -> GraphEvaluationMetrics:
    """
    Computes Structural Hamming Distance (SHD) and graph classification metrics.
    
    SHD counts the number of edge insertions, deletions, and reversals required
    to transform the estimated DAG into the ground-truth DAG.
    """
    if B_true.shape != B_est.shape:
        raise ValueError(f"Shape mismatch: B_true {B_true.shape} vs B_est {B_est.shape}")

    d = B_true.shape[0]
    B_true_bin = (B_true != 0).astype(int)
    B_est_bin = (B_est != 0).astype(int)

    # Reversals: where B_est[i,j] == 1 and B_true[j,i] == 1 (and B_true[i,j] == 0)
    reversed_edges = 0
    for i in range(d):
        for j in range(i + 1, d):
            if B_est_bin[i, j] == 1 and B_true_bin[j, i] == 1:
                reversed_edges += 1
            elif B_est_bin[j, i] == 1 and B_true_bin[i, j] == 1:
                reversed_edges += 1

    # Standard TP, FP, FN
    tp = int(np.sum((B_true_bin == 1) & (B_est_bin == 1)))
    fp = int(np.sum((B_true_bin == 0) & (B_est_bin == 1)))
    fn = int(np.sum((B_true_bin == 1) & (B_est_bin == 0)))

    # Standard SHD: diff in skeleton + reversal penalty
    diff = np.abs(B_true_bin - B_est_bin)
    # Undirected differences
    shd = int(np.sum(diff))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fdr = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2.0 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0

    return GraphEvaluationMetrics(
        shd=shd,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        reversed_edges=reversed_edges,
        tpr=tpr,
        fdr=fdr,
        f1_score=f1,
    )
