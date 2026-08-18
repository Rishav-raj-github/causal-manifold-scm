r"""
High-Dimensional Synthetic Structural Causal Data Generators.
"""

from typing import Tuple
import numpy as np


def generate_erdos_renyi_dag(
    num_nodes: int,
    edge_prob: float = 0.3,
    weight_range: Tuple[float, float] = (0.5, 2.0),
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates an Erdos-Renyi random DAG with weighted adjacency matrix.
    Upper triangular generation guarantees strict acyclicity.
    """
    rng = np.random.RandomState(random_state)
    B = np.zeros((num_nodes, num_nodes), dtype=int)
    W = np.zeros((num_nodes, num_nodes), dtype=np.float64)

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if rng.rand() < edge_prob:
                B[i, j] = 1
                # Sample weight with random sign
                w_mag = rng.uniform(weight_range[0], weight_range[1])
                sign = 1.0 if rng.rand() > 0.5 else -1.0
                W[i, j] = sign * w_mag

    # Apply random permutation of node indices to avoid trivial upper-triangular ordering
    perm = rng.permutation(num_nodes)
    B = B[perm, :][:, perm]
    W = W[perm, :][:, perm]

    return B, W


def simulate_linear_sem(
    W: np.ndarray,
    n_samples: int,
    noise_scale: float = 1.0,
    noise_type: str = "gaussian",
    random_state: int = 42,
) -> np.ndarray:
    """
    Simulates linear SEM: X = X W + U => X = U (I - W)^{-1}.
    """
    rng = np.random.RandomState(random_state)
    d = W.shape[0]

    if noise_type == "gaussian":
        U = rng.normal(0.0, noise_scale, size=(n_samples, d))
    elif noise_type == "laplace":
        U = rng.laplace(0.0, noise_scale, size=(n_samples, d))
    elif noise_type == "exponential":
        U = rng.exponential(noise_scale, size=(n_samples, d))
    else:
        U = rng.normal(0.0, noise_scale, size=(n_samples, d))

    I_minus_W = np.eye(d) - W
    try:
        X = U @ np.linalg.inv(I_minus_W)
    except np.linalg.LinAlgError:
        # Fallback to pseudoinverse if ill-conditioned
        X = U @ np.linalg.pinv(I_minus_W)

    return X


def simulate_nonlinear_additive_sem(
    B: np.ndarray,
    n_samples: int,
    noise_scale: float = 0.5,
    random_state: int = 42,
) -> np.ndarray:
    r"""
    Simulates non-linear additive noise model:
        X_j = sum_{i \in Pa(j)} sin(X_i) + cos(2 * X_i) + U_j
    """
    rng = np.random.RandomState(random_state)
    d = B.shape[0]
    X = np.zeros((n_samples, d), dtype=np.float64)

    # Find topological sort
    in_degree = np.sum(B, axis=0)
    queue = [i for i in range(d) if in_degree[i] == 0]
    order = []
    in_deg_dyn = in_degree.copy()
    while queue:
        node = queue.pop(0)
        order.append(node)
        for j in range(d):
            if B[node, j] > 0:
                in_deg_dyn[j] -= 1
                if in_deg_dyn[j] == 0:
                    queue.append(j)

    for node in order:
        parents = np.where(B[:, node] > 0)[0]
        u = rng.normal(0.0, noise_scale, size=n_samples)
        if len(parents) == 0:
            X[:, node] = u
        else:
            val = np.zeros(n_samples)
            for p in parents:
                val += np.sin(X[:, p]) + 0.5 * np.cos(2.0 * X[:, p])
            X[:, node] = val + u

    return X
