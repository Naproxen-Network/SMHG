"""
Stochastic Multilayer Hypergraph (SMHG) Model
==============================================
Defines the SMHG data structure and four network measures:
  - Stochastic multilayer hyperdegree
  - Stochastic multilayer strength
  - Stochastic multilayer hyperedge overlap
  - Stochastic multilayer local clustering coefficient
"""

import numpy as np
from collections import defaultdict


class SMHG:
    """
    Stochastic Multilayer Hypergraph.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    n_layers : int
        Number of layers.
    hyperedges_per_layer : int
        Number of hyperedges per layer.
    avg_size : float
        Average hyperedge size (minimum 2).
    weight_dist : str
        Weight distribution type ('beta', 'exponential', 'uniform').
    weight_params : tuple
        Parameters for the weight distribution.
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(self, n_nodes, n_layers, hyperedges_per_layer, avg_size=3.0,
                 weight_dist='beta', weight_params=(2, 5), seed=None):
        self.n = n_nodes
        self.L = n_layers
        self.weight_dist = weight_dist
        self.weight_params = weight_params
        self.rng = np.random.RandomState(seed)

        # Generate hyperedges for each layer
        self.hyperedges = {}
        for alpha in range(self.L):
            self.hyperedges[alpha] = self._generate_hyperedges(
                hyperedges_per_layer, avg_size)

        # Build incidence structure
        self._build_incidence()

    def _generate_hyperedges(self, n_edges, avg_size):
        """Generate random hyperedges with given average size."""
        edges = []
        for _ in range(n_edges):
            size = max(2, int(self.rng.poisson(max(0, avg_size - 2)) + 2))
            size = min(size, self.n)
            members = tuple(sorted(
                self.rng.choice(self.n, size=size, replace=False)))
            edges.append(members)
        return edges

    def _build_incidence(self):
        """Build node-to-hyperedge incidence maps."""
        self.incident = defaultdict(list)
        for alpha in range(self.L):
            for idx, e in enumerate(self.hyperedges[alpha]):
                for v in e:
                    self.incident[(v, alpha)].append(idx)

    def sample_all_weights(self, rng=None):
        """
        Sample weights for all hyperedges in all layers.

        Returns
        -------
        weights : dict
            {layer_index: np.array of shape (n_hyperedges,)}
        """
        if rng is None:
            rng = self.rng
        weights = {}
        for alpha in range(self.L):
            n_edges = len(self.hyperedges[alpha])
            if self.weight_dist == 'beta':
                weights[alpha] = rng.beta(*self.weight_params, size=n_edges)
            elif self.weight_dist == 'exponential':
                weights[alpha] = rng.exponential(
                    self.weight_params[0], size=n_edges)
            else:
                weights[alpha] = rng.uniform(0, 1, size=n_edges)
        return weights

    # ----------------------------------------------------------------
    #  Network Measures
    # ----------------------------------------------------------------

    def hyperdegree(self, v, alpha, weights):
        """
        Stochastic multilayer hyperdegree.
        D(v, alpha) = sum_{e in E_alpha : v in e} X_e^(alpha)
        """
        indices = self.incident.get((v, alpha), [])
        if not indices:
            return 0.0
        return float(np.sum(weights[alpha][indices]))

    def strength(self, v, alpha, weights):
        """
        Stochastic multilayer strength.
        S(v, alpha) = sum_{e in E_alpha : v in e} |e| * X_e^(alpha)
        """
        indices = self.incident.get((v, alpha), [])
        if not indices:
            return 0.0
        total = 0.0
        for i in indices:
            total += len(self.hyperedges[alpha][i]) * weights[alpha][i]
        return total

    def overlap(self, v, alpha, beta, weights):
        """
        Stochastic multilayer hyperedge overlap between layers alpha and beta.
        """
        d_a = self.hyperdegree(v, alpha, weights)
        d_b = self.hyperdegree(v, beta, weights)
        if d_a == 0 or d_b == 0:
            return 0.0

        idx_a = self.incident.get((v, alpha), [])
        idx_b = self.incident.get((v, beta), [])

        numerator = 0.0
        for ia in idx_a:
            ea = set(self.hyperedges[alpha][ia])
            wa = weights[alpha][ia]
            for ib in idx_b:
                eb = set(self.hyperedges[beta][ib])
                inter = ea & eb
                if len(inter) > 0:
                    numerator += len(inter) * wa * weights[beta][ib]

        return numerator / np.sqrt(d_a * d_b)

    def clustering(self, v, alpha, beta, weights):
        """
        Stochastic multilayer local clustering coefficient.
        """
        idx_a = self.incident.get((v, alpha), [])
        d_alpha = len(idx_a)
        if d_alpha == 0:
            return 0.0

        denom_sum = sum(len(self.hyperedges[alpha][i]) - 1 for i in idx_a)
        denom = d_alpha * denom_sum
        if denom == 0:
            return 0.0

        numerator = 0.0
        for ia in idx_a:
            ea = self.hyperedges[alpha][ia]
            wa = weights[alpha][ia]
            for vj in ea:
                if vj == v:
                    continue
                idx_b = self.incident.get((vj, beta), [])
                for ib in idx_b:
                    numerator += wa * weights[beta][ib]

        return numerator / denom


# ====================================================================
#  Helper Functions
# ====================================================================

def compute_measure(smhg, v, layer, measure_name, weights):
    """Compute a named measure for node v in the given layer."""
    if measure_name == 'hyperdegree':
        return smhg.hyperdegree(v, layer, weights)
    elif measure_name == 'strength':
        return smhg.strength(v, layer, weights)
    elif measure_name == 'overlap':
        beta = (layer + 1) % smhg.L
        return smhg.overlap(v, layer, beta, weights)
    elif measure_name == 'clustering':
        beta = (layer + 1) % smhg.L
        return smhg.clustering(v, layer, beta, weights)
    else:
        raise ValueError(f"Unknown measure: {measure_name}")


def compute_true_distribution(smhg, measure_name, layer, n_iter=500, seed=42):
    """
    Compute the ground-truth distribution of a measure via exhaustive
    Monte Carlo sampling.

    Returns
    -------
    samples : np.ndarray
        Array of measure values (n_iter * n_nodes entries).
    """
    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(n_iter):
        weights = smhg.sample_all_weights(rng=rng)
        for v in range(smhg.n):
            samples.append(compute_measure(smhg, v, layer, measure_name, weights))
    return np.array(samples)


def create_dataset(name, seed=42):
    """
    Create a named synthetic SMHG dataset.

    Available: 'SMHG-S', 'SMHG-M', 'SMHG-L'
    """
    configs = {
        'SMHG-XS': dict(n_nodes=50,   n_layers=3,  hyperedges_per_layer=80,   avg_size=3.2),
        'SMHG-S':  dict(n_nodes=200,  n_layers=4,  hyperedges_per_layer=400,  avg_size=4.1),
        'SMHG-M':  dict(n_nodes=500,  n_layers=5,  hyperedges_per_layer=1000, avg_size=5.0),
        'SMHG-L':  dict(n_nodes=800,  n_layers=7,  hyperedges_per_layer=1500, avg_size=5.5),
        'SMHG-XL': dict(n_nodes=1000, n_layers=10, hyperedges_per_layer=2000, avg_size=6.0),
    }
    if name not in configs:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(configs.keys())}")
    return SMHG(**configs[name], seed=seed)
