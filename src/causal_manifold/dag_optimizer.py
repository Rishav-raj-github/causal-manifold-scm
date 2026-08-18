"""
Exact Continuous Constrained DAG Optimization via Augmented Lagrangian Formulation.

Implements the differentiable characterization of acyclicity:
    h(W) = Tr(exp(W ⊙ W)) - d = 0
with analytical gradient:
    ∇_W h(W) = 2 * (exp(W ⊙ W))^T ⊙ W
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import scipy.linalg as sla


@dataclass(frozen=True)
class DAGStructureResult:
    """Mathematical representation of learned DAG adjacency and diagnostics."""
    adjacency_matrix: np.ndarray
    weighted_matrix: np.ndarray
    acyclicity_score: float
    augmented_loss: float
    converged: bool
    iterations: int
    topological_order: Optional[Tuple[int, ...]]


class NOTEARSOptimizer:
    """
    Continuous Augmented Lagrangian DAG Discovery Optimizer (NOTEARS Formulation).
    
    Solves the continuous non-convex constrained optimization problem:
        min_{W} F(W) + lambda * ||W||_1
        subject to h(W) = Tr(exp(W ⊙ W)) - d = 0
    where:
        F(W) = 1/(2n) * ||X - XW||_F^2
        h(W) = Tr(exp(W ⊙ W)) - d
    """

    def __init__(
        self,
        lambda_l1: float = 0.01,
        max_iter: int = 100,
        inner_iter: int = 150,
        h_tol: float = 1e-8,
        rho_max: float = 1e+16,
        rho_init: float = 1.0,
        gamma: float = 10.0,
        learning_rate: float = 1e-3,
    ) -> None:
        self.lambda_l1 = float(lambda_l1)
        self.max_iter = int(max_iter)
        self.inner_iter = int(inner_iter)
        self.h_tol = float(h_tol)
        self.rho_max = float(rho_max)
        self.rho_init = float(rho_init)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)

    @staticmethod
    def compute_acyclicity_constraint(W: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Computes the acyclicity constraint h(W) and its analytical gradient ∇_W h(W).
        
        h(W) = Tr(exp(W ⊙ W)) - d
        ∇_W h(W) = 2 * (exp(W ⊙ W))^T ⊙ W
        """
        d = W.shape[0]
        M = np.clip(W * W, 0.0, 20.0) # Prevent exponent overflow
        E = sla.expm(M)
        h = float(np.trace(E) - d)
        grad_h = 2.0 * (E.T * W)
        return max(0.0, h), grad_h

    @staticmethod
    def _loss_and_grad(
        W: np.ndarray,
        X: np.ndarray,
        alpha: float,
        rho: float,
        lambda_l1: float,
    ) -> Tuple[float, np.ndarray]:
        """
        Computes Augmented Lagrangian loss and subgradient:
            L(W) = F(W) + alpha * h(W) + (rho / 2) * (h(W))^2 + lambda * ||W||_1
        """
        n, d = X.shape
        # Least squares empirical risk: 1/(2n) * ||X - XW||_F^2
        R = X - X @ W
        f_loss = 0.5 / n * float(np.sum(R ** 2))
        grad_f = -1.0 / n * (X.T @ R)

        h, grad_h = NOTEARSOptimizer.compute_acyclicity_constraint(W)
        
        # Augmented Lagrangian term: alpha * h + 0.5 * rho * h^2
        lagrange_loss = alpha * h + 0.5 * rho * (h ** 2)
        grad_lagrange = (alpha + rho * h) * grad_h

        # L1 regularizer proximal component handled via smooth approximation or subgradient
        l1_loss = lambda_l1 * float(np.sum(np.abs(W)))
        grad_l1 = lambda_l1 * np.sign(W)

        total_loss = f_loss + lagrange_loss + l1_loss
        total_grad = grad_f + grad_lagrange + grad_l1
        
        # Gradient clipping for stability
        grad_norm = np.linalg.norm(total_grad)
        if grad_norm > 10.0:
            total_grad = total_grad * (10.0 / grad_norm)

        # Enforce zero diagonal (no self-loops)
        np.fill_diagonal(total_grad, 0.0)
        return total_loss, total_grad

    def fit(self, X: np.ndarray, threshold: float = 0.3) -> DAGStructureResult:
        """
        Fits continuous DAG adjacency over continuous observational matrix X (n x d).
        """
        if X.ndim != 2:
            raise ValueError(f"Input data must be 2D matrix (n x d), got shape {X.shape}")
        
        n, d = X.shape
        # Standardize features
        X_std = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
        
        W = np.zeros((d, d), dtype=np.float64)
        alpha = 0.0
        rho = self.rho_init
        h_prev = np.inf

        converged = False
        iteration = 0

        for iteration in range(1, self.max_iter + 1):
            lr = self.learning_rate
            for _ in range(self.inner_iter):
                loss, grad = self._loss_and_grad(W, X_std, alpha, rho, self.lambda_l1)
                
                # Gradient update
                W_next = W - lr * grad
                np.fill_diagonal(W_next, 0.0)
                
                # Soft thresholding for exact L1 sparsity
                if self.lambda_l1 > 0:
                    shrink = lr * self.lambda_l1
                    W_next = np.sign(W_next) * np.maximum(np.abs(W_next) - shrink, 0.0)
                    np.fill_diagonal(W_next, 0.0)
                    
                if np.max(np.abs(W_next - W)) < 1e-6:
                    W = W_next
                    break
                W = W_next

            h_curr, _ = self.compute_acyclicity_constraint(W)
            
            if h_curr <= self.h_tol:
                converged = True
                break
                
            if h_curr > 0.25 * h_prev:
                rho = min(rho * self.gamma, self.rho_max)
            
            alpha += rho * h_curr
            h_prev = h_curr

        # Post-processing: hard thresholding to remove spurious edges
        W_est = np.copy(W)
        W_est[np.abs(W_est) < threshold] = 0.0
        np.fill_diagonal(W_est, 0.0)

        # Binary adjacency
        B_est = (np.abs(W_est) > 0.0).astype(int)
        
        # Verify topological sort
        topological_order = self._extract_topological_sort(B_est)
        final_h, _ = self.compute_acyclicity_constraint(W_est)
        final_loss, _ = self._loss_and_grad(W_est, X_std, alpha, rho, self.lambda_l1)

        return DAGStructureResult(
            adjacency_matrix=B_est,
            weighted_matrix=W_est,
            acyclicity_score=final_h,
            augmented_loss=final_loss,
            converged=converged or (final_h < 1e-4),
            iterations=iteration,
            topological_order=topological_order,
        )

    @staticmethod
    def _extract_topological_sort(B: np.ndarray) -> Optional[Tuple[int, ...]]:
        """Kahn's algorithm for extracting exact topological ordering."""
        d = B.shape[0]
        in_degree = np.sum(B, axis=0)
        queue = [i for i in range(d) if in_degree[i] == 0]
        order = []

        in_deg_dynamic = in_degree.copy()
        while queue:
            node = queue.pop(0)
            order.append(node)
            for neighbor in range(d):
                if B[node, neighbor] > 0:
                    in_deg_dynamic[neighbor] -= 1
                    if in_deg_dynamic[neighbor] == 0:
                        queue.append(neighbor)

        if len(order) == d:
            return tuple(order)
        return None
