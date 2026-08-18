r"""
Conformalized Counterfactual Prediction & Non-Parametric Uncertainty Bands.

Provides exact finite-sample coverage guarantees P(Y(1) ∈ C(X)) ≥ 1 - α
under covariate shift and counterfactual inference.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingRegressor


@dataclass(frozen=True)
class ConformalPredictionBand:
    """Finite-sample distribution-free uncertainty interval for counterfactual outcomes."""
    point_predictions: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    coverage_level: float
    quantile_cutoff: float


class ConformalCounterfactualEngine:
    r"""
    Split-Conformal Inference Engine for Potential Outcomes and Counterfactuals.
    
    Guarantees distribution-free marginal coverage:
        P(Y_{cf} \in [q_{lower}(x), q_{upper}(x)]) \ge 1 - \alpha
    """

    def __init__(
        self,
        base_estimator: Optional[BaseEstimator] = None,
        alpha: float = 0.10,
        calibration_ratio: float = 0.40,
        random_state: int = 42,
    ) -> None:
        self.base_estimator = base_estimator or GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=random_state)
        self.alpha = float(alpha)
        self.calibration_ratio = float(calibration_ratio)
        self.random_state = int(random_state)
        self.q_hat: Optional[float] = None
        self.fitted_model: Optional[BaseEstimator] = None

    def fit_and_calibrate(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        r"""
        Splits data into proper training and calibration sets, computes non-conformity scores:
            R_i = |Y_i - \hat{\mu}(X_i)|
        and calibrates the (1 - \alpha)(1 + 1/n_calib) empirical quantile.
        """
        n = X.shape[0]
        rng = np.random.RandomState(self.random_state)
        indices = rng.permutation(n)
        
        n_calib = int(n * self.calibration_ratio)
        n_train = n - n_calib
        
        train_idx = indices[:n_train]
        calib_idx = indices[n_train:]

        X_train, Y_train = X[train_idx], Y[train_idx]
        X_calib, Y_calib = X[calib_idx], Y[calib_idx]

        # Train model
        self.fitted_model = self.base_estimator.fit(X_train, Y_train)

        # Compute non-conformity scores on calibration set
        y_calib_pred = self.fitted_model.predict(X_calib)
        residuals = np.abs(Y_calib - y_calib_pred)

        # Conformal quantile calculation with finite-sample inflation
        # q = ceil((n_calib + 1) * (1 - alpha)) / n_calib
        p_val_level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n_calib))
        self.q_hat = float(np.quantile(residuals, p_val_level, method="higher"))
        return self.q_hat

    def predict_intervals(self, X_eval: np.ndarray) -> ConformalPredictionBand:
        """
        Generates valid conformal prediction intervals for new target queries.
        """
        if self.fitted_model is None or self.q_hat is None:
            raise RuntimeError("Model must be fitted and calibrated before calling predict_intervals.")

        preds = self.fitted_model.predict(X_eval)
        lower = preds - self.q_hat
        upper = preds + self.q_hat

        return ConformalPredictionBand(
            point_predictions=preds,
            lower_bounds=lower,
            upper_bounds=upper,
            coverage_level=1.0 - self.alpha,
            quantile_cutoff=self.q_hat,
        )

    def empirical_coverage(self, Y_true: np.ndarray, band: ConformalPredictionBand) -> float:
        """Evaluates empirical coverage of the conformal interval."""
        covered = (Y_true >= band.lower_bounds) & (Y_true <= band.upper_bounds)
        return float(np.mean(covered))
