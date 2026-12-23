"""Minimal implementation of stochastic multilayer hypergraphs."""

from .dynamics import (
    simulate_hypergraph_kuramoto,
    simulate_hypergraph_sis,
    simulate_pairwise_kuramoto,
    simulate_pairwise_sis,
)
from .estimation import (
    GuidedDistributionEstimator,
    LearningAutomaton,
    UniformDistributionEstimator,
)
from .metrics import (
    cdf_correlation,
    compare_distributions,
    kl_divergence,
    kolmogorov_smirnov,
    normalized_cdf_rmse,
)
from .model import SMHG, StochasticMultilayerHypergraph
from .representations import (
    build_incidence_matrix,
    build_pairwise_projection,
    interaction_budget_weights,
)

__all__ = [
    "SMHG",
    "StochasticMultilayerHypergraph",
    "LearningAutomaton",
    "GuidedDistributionEstimator",
    "UniformDistributionEstimator",
    "build_incidence_matrix",
    "build_pairwise_projection",
    "interaction_budget_weights",
    "simulate_pairwise_sis",
    "simulate_hypergraph_sis",
    "simulate_pairwise_kuramoto",
    "simulate_hypergraph_kuramoto",
    "kolmogorov_smirnov",
    "cdf_correlation",
    "normalized_cdf_rmse",
    "kl_divergence",
    "compare_distributions",
]
