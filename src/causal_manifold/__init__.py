"""
CausalManifold-SCM: Non-Linear Continuous DAG Discovery, Double Machine Learning,
and Conformalized Counterfactual Bounds.

Formal Mathematical Framework for Identifiable Structural Causal Models.
"""

from .dag_optimizer import NOTEARSOptimizer, DAGStructureResult
from .structural_equations import StructuralCausalModel, CausalMechanism, NoiseDistribution
from .double_ml import DoubleMachineLearningCATE, OrthogonalScoreEstimator
from .conformal import ConformalCounterfactualEngine, ConformalPredictionBand

__version__ = "0.1.0"
__all__ = [
    "NOTEARSOptimizer",
    "DAGStructureResult",
    "StructuralCausalModel",
    "CausalMechanism",
    "NoiseDistribution",
    "DoubleMachineLearningCATE",
    "OrthogonalScoreEstimator",
    "ConformalCounterfactualEngine",
    "ConformalPredictionBand",
]
