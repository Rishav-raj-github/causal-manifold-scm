"""
Double Machine Learning (DML) for Heterogeneous Causal Effect Estimation.

Implements Neyman-Orthogonal Scores and Cross-Fitting to overcome
regularization bias and achieve root-N asymptotic normality:
    ψ(W; θ, η) = (Y - l(X) - θ * (D - m(X))) * (D - m(X)) = 0
where:
    l(X) = E[Y | X] (outcome nuisance model)
    m(X) = E[D | X] (propensity/treatment nuisance model)
    θ = Average Treatment Effect (ATE / CATE)
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class OrthogonalScoreEstimator:
    """Statistical summary of Double Machine Learning point estimate and asymptotic confidence intervals."""
    theta: float
    std_error: float
    t_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    nuisance_r2_y: float
    nuisance_r2_d: float
    n_samples: int


class DoubleMachineLearningCATE:
    """
    Neyman-Orthogonal Partially Linear Regression Model (PLR).
    
    Y = D * θ_0 + g_0(X) + U,   E[U | D, X] = 0
    D = m_0(X) + V,             E[V | X] = 0
    
    Uses Robinson's transformation (1988) + K-fold cross-fitting (Chernozhukov et al. 2018).
    """

    def __init__(
        self,
        model_y: Optional[BaseEstimator] = None,
        model_d: Optional[BaseEstimator] = None,
        n_splits: int = 5,
        alpha_ci: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.model_y = model_y or GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=random_state)
        self.model_d = model_d or RandomForestRegressor(n_estimators=100, max_depth=4, random_state=random_state)
        self.n_splits = int(n_splits)
        self.alpha_ci = float(alpha_ci)
        self.random_state = int(random_state)

    def fit(
        self,
        X: np.ndarray,
        D: np.ndarray,
        Y: np.ndarray,
    ) -> OrthogonalScoreEstimator:
        """
        Fits DML estimator using Neyman-orthogonal cross-fitting.
        
        Parameters:
            X: Confounder matrix (n x p)
            D: Treatment vector or continuous exposure (n,)
            Y: Outcome vector (n,)
        """
        n = X.shape[0]
        D_flat = D.ravel()
        Y_flat = Y.ravel()

        y_hat = np.zeros(n, dtype=np.float64)
        d_hat = np.zeros(n, dtype=np.float64)

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for train_idx, test_idx in kf.split(X):
            X_tr, X_te = X[train_idx], X[test_idx]
            Y_tr = Y_flat[train_idx]
            D_tr = D_flat[train_idx]

            # Fit nuisance models
            clf_y = clone(self.model_y).fit(X_tr, Y_tr)
            clf_d = clone(self.model_d).fit(X_tr, D_tr)

            # Predict out-of-fold residuals
            y_hat[test_idx] = clf_y.predict(X_te)
            d_hat[test_idx] = clf_d.predict(X_te)

        # Residualize: Y_res = Y - E[Y|X], D_res = D - E[D|X]
        Y_res = Y_flat - y_hat
        D_res = D_flat - d_hat

        # Neyman-Orthogonal moment condition solver
        # E[ (Y_res - θ * D_res) * D_res ] = 0 => θ = Cov(Y_res, D_res) / Var(D_res)
        denominator = float(np.dot(D_res, D_res))
        if denominator < 1e-12:
            raise RuntimeError("Variance of treatment residual is near zero; strict multicollinearity.")
        
        theta = float(np.dot(D_res, Y_res) / denominator)

        # Asymptotic variance via Huber-White sandwich estimator
        psi = (Y_res - theta * D_res) * D_res
        J = denominator / n
        sigma2_hat = float(np.mean(psi ** 2) / (J ** 2))
        std_err = float(np.sqrt(sigma2_hat / n))

        # Test statistics under standard normal asymptotic limit
        from scipy.stats import norm
        z_crit = float(norm.ppf(1.0 - self.alpha_ci / 2.0))
        t_stat = theta / (std_err + 1e-12)
        p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))

        ci_lower = theta - z_crit * std_err
        ci_upper = theta + z_crit * std_err

        # Diagnostic R2 for nuisance prediction quality
        ss_tot_y = np.sum((Y_flat - np.mean(Y_flat)) ** 2) + 1e-12
        ss_res_y = np.sum((Y_flat - y_hat) ** 2)
        r2_y = float(1.0 - ss_res_y / ss_tot_y)

        ss_tot_d = np.sum((D_flat - np.mean(D_flat)) ** 2) + 1e-12
        ss_res_d = np.sum((D_flat - d_hat) ** 2)
        r2_d = float(1.0 - ss_res_d / ss_tot_d)

        return OrthogonalScoreEstimator(
            theta=theta,
            std_error=std_err,
            t_statistic=t_stat,
            p_value=p_val,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            nuisance_r2_y=r2_y,
            nuisance_r2_d=r2_d,
            n_samples=n,
        )
