r"""
Structural Causal Models (SCMs), Intervention Operators, and Counterfactual Inference.

Implements Pearl's do-calculus semantics:
1. Observational distribution P(X)
2. Interventional distribution P(X | do(X_i = x))
3. Counterfactual distribution P(Y_{X \leftarrow x} | E = e) via Abduction-Action-Prediction.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class NoiseDistribution:
    """Parametric or empirical exogenous noise distribution."""
    name: str = "gaussian"
    params: Dict[str, float] = field(default_factory=lambda: {"loc": 0.0, "scale": 1.0})

    def sample(self, size: int) -> np.ndarray:
        if self.name == "gaussian":
            return np.random.normal(self.params["loc"], self.params["scale"], size=size)
        elif self.name == "uniform":
            return np.random.uniform(self.params.get("low", -1.0), self.params.get("high", 1.0), size=size)
        elif self.name == "laplace":
            return np.random.laplace(self.params["loc"], self.params["scale"], size=size)
        else:
            return np.random.normal(0.0, 1.0, size=size)


@dataclass
class CausalMechanism:
    """Non-linear structural causal assignment function f_i(Pa_i, U_i)."""
    node_id: int
    parents: List[int]
    func: Callable[[np.ndarray, np.ndarray], np.ndarray]
    noise_dist: NoiseDistribution = field(default_factory=NoiseDistribution)

    def evaluate(self, parent_values: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Evaluates X_i = f_i(Pa_i, U_i)."""
        return self.func(parent_values, noise)


class StructuralCausalModel:
    """
    Non-Linear Structural Causal Model (SCM).
    
    Formal definition:
        M = <U, V, F, P(U)>
    where:
        U: Exogenous noise variables
        V: Endogenous observed variables
        F = {f_1, ..., f_d}: Set of deterministic causal mechanisms
        P(U): Joint probability distribution of exogenous background variables.
    """

    def __init__(self, num_nodes: int) -> None:
        self.num_nodes = num_nodes
        self.mechanisms: Dict[int, CausalMechanism] = {}
        self.adjacency: np.ndarray = np.zeros((num_nodes, num_nodes), dtype=int)

    def add_mechanism(
        self,
        node_id: int,
        parents: List[int],
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        noise_dist: Optional[NoiseDistribution] = None,
    ) -> None:
        """Registers a structural assignment equation."""
        if node_id >= self.num_nodes or any(p >= self.num_nodes for p in parents):
            raise ValueError("Node IDs must be strictly less than num_nodes.")
        if node_id in parents:
            raise ValueError(f"Self-loop detected on node {node_id}.")

        self.mechanisms[node_id] = CausalMechanism(
            node_id=node_id,
            parents=parents,
            func=func,
            noise_dist=noise_dist or NoiseDistribution(),
        )
        for p in parents:
            self.adjacency[p, node_id] = 1

    def get_topological_ordering(self) -> List[int]:
        """Calculates topological ordering of the DAG."""
        in_degree = np.sum(self.adjacency, axis=0)
        queue = [i for i in range(self.num_nodes) if in_degree[i] == 0]
        order = []
        
        in_deg_dyn = in_degree.copy()
        while queue:
            node = queue.pop(0)
            order.append(node)
            for neighbor in range(self.num_nodes):
                if self.adjacency[node, neighbor] > 0:
                    in_deg_dyn[neighbor] -= 1
                    if in_deg_dyn[neighbor] == 0:
                        queue.append(neighbor)

        if len(order) != self.num_nodes:
            raise RuntimeError("SCM graph contains a cycle; must be a valid DAG.")
        return order

    def sample_observational(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Samples observational distribution P(V).
        Returns (V, U) where V is (n x d) and U is (n x d).
        """
        order = self.get_topological_ordering()
        V = np.zeros((n_samples, self.num_nodes), dtype=np.float64)
        U = np.zeros((n_samples, self.num_nodes), dtype=np.float64)

        for i in range(self.num_nodes):
            U[:, i] = self.mechanisms[i].noise_dist.sample(n_samples)

        for node in order:
            mech = self.mechanisms[node]
            if not mech.parents:
                parent_vals = np.zeros((n_samples, 0))
            else:
                parent_vals = V[:, mech.parents]
            V[:, node] = mech.evaluate(parent_vals, U[:, node])

        return V, U

    def sample_interventional(
        self,
        n_samples: int,
        interventions: Dict[int, float],
    ) -> np.ndarray:
        """
        Simulates Pearl's do-operator: P(V | do(X_k = c_k)).
        Truncated factorization replaces f_k with constant assignment c_k.
        """
        order = self.get_topological_ordering()
        V = np.zeros((n_samples, self.num_nodes), dtype=np.float64)
        U = np.zeros((n_samples, self.num_nodes), dtype=np.float64)

        for i in range(self.num_nodes):
            U[:, i] = self.mechanisms[i].noise_dist.sample(n_samples)

        for node in order:
            if node in interventions:
                V[:, node] = interventions[node]
            else:
                mech = self.mechanisms[node]
                parent_vals = np.zeros((n_samples, 0)) if not mech.parents else V[:, mech.parents]
                V[:, node] = mech.evaluate(parent_vals, U[:, node])

        return V

    def compute_counterfactual(
        self,
        evidence: Dict[int, float],
        intervention: Dict[int, float],
        noise_inversion_solver: Optional[Callable[[int, float, np.ndarray], float]] = None,
    ) -> Dict[int, float]:
        """
        Executes Pearl's 3-Step Counterfactual Algorithm:
        1. Abduction: Infer exogenous background state U = u from evidence E = e.
        2. Action: Modify SCM into submodel M_x by replacing structural equations with do(X=x).
        3. Prediction: Compute target variables in M_x under inferred background state u.
        """
        # Step 1: Abduction (Assume additive noise f(pa) + u when default solver is used)
        u_inferred = {}
        for node in range(self.num_nodes):
            mech = self.mechanisms[node]
            pa_vals = np.array([evidence[p] for p in mech.parents]) if mech.parents else np.zeros((0,))
            e_val = evidence[node]
            
            if noise_inversion_solver is not None:
                u_inferred[node] = noise_inversion_solver(node, e_val, pa_vals)
            else:
                # Additive noise inversion fallback: u = x - f(pa, 0)
                deterministic_part = mech.evaluate(pa_vals.reshape(1, -1), np.zeros(1))[0]
                u_inferred[node] = float(e_val - deterministic_part)

        # Step 2 & 3: Action & Prediction
        order = self.get_topological_ordering()
        cf_values = {}
        for node in order:
            if node in intervention:
                cf_values[node] = intervention[node]
            else:
                mech = self.mechanisms[node]
                pa_vals = np.array([cf_values[p] for p in mech.parents]).reshape(1, -1) if mech.parents else np.zeros((1, 0))
                u_val = np.array([u_inferred[node]])
                cf_values[node] = float(mech.evaluate(pa_vals, u_val)[0])

        return cf_values
