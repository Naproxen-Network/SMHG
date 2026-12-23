"""Core stochastic multilayer hypergraph data structure and measures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

WeightMap = dict[int, np.ndarray]


class StochasticMultilayerHypergraph:
    """A multilayer hypergraph with independently sampled hyperedge weights.

    The default constructor generates a synthetic topology. Use
    :meth:`from_hyperedges` to attach the model to an existing topology.
    Nodes are represented by consecutive integer IDs ``0, ..., n_nodes - 1``.
    """

    SUPPORTED_WEIGHT_DISTRIBUTIONS = {"beta", "exponential", "uniform"}

    def __init__(
        self,
        n_nodes: int,
        n_layers: int,
        hyperedges_per_layer: int,
        average_edge_size: float = 3.0,
        weight_distribution: str = "beta",
        weight_parameters: tuple[float, ...] = (2.0, 5.0),
        seed: int | None = None,
    ) -> None:
        self._validate_configuration(
            n_nodes,
            n_layers,
            weight_distribution,
            weight_parameters,
        )
        if hyperedges_per_layer < 0:
            raise ValueError("hyperedges_per_layer must be non-negative")
        if average_edge_size < 2:
            raise ValueError("average_edge_size must be at least 2")

        self.n_nodes = int(n_nodes)
        self.n_layers = int(n_layers)
        self.weight_distribution = weight_distribution
        self.weight_parameters = tuple(weight_parameters)
        self.random_state = np.random.RandomState(seed)
        self.hyperedges = {
            layer: self._generate_hyperedges(
                hyperedges_per_layer,
                average_edge_size,
            )
            for layer in range(self.n_layers)
        }
        self._build_incidence()

    @classmethod
    def from_hyperedges(
        cls,
        n_nodes: int,
        hyperedges: Mapping[int, Sequence[Sequence[int]]],
        weight_distribution: str = "beta",
        weight_parameters: tuple[float, ...] = (2.0, 5.0),
        seed: int | None = None,
    ) -> "StochasticMultilayerHypergraph":
        """Construct a model from an explicit layer-to-hyperedges mapping."""
        if not hyperedges:
            raise ValueError("hyperedges must contain at least one layer")
        layers = sorted(hyperedges)
        if layers != list(range(len(layers))):
            raise ValueError("layer IDs must be consecutive integers starting at 0")

        cls._validate_configuration(
            n_nodes,
            len(layers),
            weight_distribution,
            weight_parameters,
        )
        instance = cls.__new__(cls)
        instance.n_nodes = int(n_nodes)
        instance.n_layers = len(layers)
        instance.weight_distribution = weight_distribution
        instance.weight_parameters = tuple(weight_parameters)
        instance.random_state = np.random.RandomState(seed)
        instance.hyperedges = {}

        for layer in layers:
            cleaned_edges: list[tuple[int, ...]] = []
            for edge in hyperedges[layer]:
                members = tuple(sorted(set(int(node) for node in edge)))
                if len(members) < 2:
                    raise ValueError("every hyperedge must contain at least two nodes")
                if members[0] < 0 or members[-1] >= n_nodes:
                    raise ValueError("hyperedge contains a node outside the valid range")
                cleaned_edges.append(members)
            instance.hyperedges[layer] = cleaned_edges

        instance._build_incidence()
        return instance

    @staticmethod
    def _validate_configuration(
        n_nodes: int,
        n_layers: int,
        weight_distribution: str,
        weight_parameters: tuple[float, ...],
    ) -> None:
        if n_nodes < 2:
            raise ValueError("n_nodes must be at least 2")
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        if weight_distribution not in (
            StochasticMultilayerHypergraph.SUPPORTED_WEIGHT_DISTRIBUTIONS
        ):
            raise ValueError(
                f"unsupported weight distribution: {weight_distribution}"
            )
        if weight_distribution == "beta":
            if len(weight_parameters) != 2 or min(weight_parameters) <= 0:
                raise ValueError("beta weights require two positive parameters")
        elif weight_distribution == "exponential":
            if len(weight_parameters) != 1 or weight_parameters[0] <= 0:
                raise ValueError("exponential weights require one positive scale")

    def _generate_hyperedges(
        self,
        number_of_edges: int,
        average_edge_size: float,
    ) -> list[tuple[int, ...]]:
        edges = []
        for _ in range(number_of_edges):
            size = max(
                2,
                int(
                    self.random_state.poisson(
                        max(0.0, average_edge_size - 2.0)
                    )
                    + 2
                ),
            )
            size = min(size, self.n_nodes)
            members = self.random_state.choice(
                self.n_nodes,
                size=size,
                replace=False,
            )
            edges.append(tuple(sorted(int(node) for node in members)))
        return edges

    def _build_incidence(self) -> None:
        self.incident_edges: defaultdict[tuple[int, int], list[int]] = (
            defaultdict(list)
        )
        for layer, edges in self.hyperedges.items():
            for edge_index, edge in enumerate(edges):
                for node in edge:
                    self.incident_edges[(node, layer)].append(edge_index)

    def sample_weights(
        self,
        random_state: np.random.RandomState | None = None,
    ) -> WeightMap:
        """Sample one independent weight for every hyperedge."""
        rng = self.random_state if random_state is None else random_state
        weights: WeightMap = {}
        for layer, edges in self.hyperedges.items():
            number_of_edges = len(edges)
            if self.weight_distribution == "beta":
                weights[layer] = rng.beta(
                    *self.weight_parameters,
                    size=number_of_edges,
                )
            elif self.weight_distribution == "exponential":
                weights[layer] = rng.exponential(
                    self.weight_parameters[0],
                    size=number_of_edges,
                )
            else:
                weights[layer] = rng.uniform(0.0, 1.0, size=number_of_edges)
        return weights

    def hyperdegree(self, node: int, layer: int, weights: WeightMap) -> float:
        """Weighted number of incident hyperedges in one layer."""
        indices = self.incident_edges.get((node, layer), [])
        return float(np.sum(weights[layer][indices])) if indices else 0.0

    def strength(self, node: int, layer: int, weights: WeightMap) -> float:
        """Size-weighted sum of incident hyperedges in one layer."""
        return float(
            sum(
                len(self.hyperedges[layer][index]) * weights[layer][index]
                for index in self.incident_edges.get((node, layer), [])
            )
        )

    def overlap(
        self,
        node: int,
        source_layer: int,
        target_layer: int,
        weights: WeightMap,
    ) -> float:
        """Weighted overlap of hyperedges incident to a node across two layers."""
        source_degree = self.hyperdegree(node, source_layer, weights)
        target_degree = self.hyperdegree(node, target_layer, weights)
        if source_degree == 0.0 or target_degree == 0.0:
            return 0.0

        numerator = 0.0
        for source_index in self.incident_edges.get((node, source_layer), []):
            source_edge = set(self.hyperedges[source_layer][source_index])
            for target_index in self.incident_edges.get((node, target_layer), []):
                target_edge = set(self.hyperedges[target_layer][target_index])
                numerator += (
                    len(source_edge & target_edge)
                    * weights[source_layer][source_index]
                    * weights[target_layer][target_index]
                )
        return numerator / np.sqrt(source_degree * target_degree)

    def clustering(
        self,
        node: int,
        source_layer: int,
        target_layer: int,
        weights: WeightMap,
    ) -> float:
        """Local cross-layer clustering coefficient."""
        source_indices = self.incident_edges.get((node, source_layer), [])
        denominator = len(source_indices) * sum(
            len(self.hyperedges[source_layer][index]) - 1
            for index in source_indices
        )
        if denominator == 0:
            return 0.0

        numerator = 0.0
        for source_index in source_indices:
            source_edge = self.hyperedges[source_layer][source_index]
            source_weight = weights[source_layer][source_index]
            for neighbor in source_edge:
                if neighbor == node:
                    continue
                for target_index in self.incident_edges.get(
                    (neighbor, target_layer),
                    [],
                ):
                    numerator += (
                        source_weight * weights[target_layer][target_index]
                    )
        return numerator / denominator

    def measure(
        self,
        name: str,
        node: int,
        layer: int,
        weights: WeightMap,
        target_layer: int | None = None,
    ) -> float:
        """Evaluate a named measure with a uniform interface."""
        if name == "hyperdegree":
            return self.hyperdegree(node, layer, weights)
        if name == "strength":
            return self.strength(node, layer, weights)

        other_layer = (
            (layer + 1) % self.n_layers
            if target_layer is None
            else target_layer
        )
        if name == "overlap":
            return self.overlap(node, layer, other_layer, weights)
        if name == "clustering":
            return self.clustering(node, layer, other_layer, weights)
        raise ValueError(f"unknown measure: {name}")

    def sample_measure_distribution(
        self,
        name: str,
        layer: int,
        iterations: int = 500,
        seed: int = 42,
        target_layer: int | None = None,
    ) -> np.ndarray:
        """Estimate a measure distribution by Monte Carlo sampling."""
        rng = np.random.RandomState(seed)
        samples = np.empty(iterations * self.n_nodes, dtype=float)
        offset = 0
        for _ in range(iterations):
            weights = self.sample_weights(rng)
            for node in range(self.n_nodes):
                samples[offset] = self.measure(
                    name,
                    node,
                    layer,
                    weights,
                    target_layer,
                )
                offset += 1
        return samples


SMHG = StochasticMultilayerHypergraph
