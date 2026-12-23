"""Distribution estimators for stochastic multilayer hypergraph measures."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

from .model import StochasticMultilayerHypergraph


class LearningAutomaton:
    """Two-action linear reward-inaction learning automaton."""

    def __init__(self, learning_rate: float = 0.005) -> None:
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        self.learning_rate = learning_rate
        self.probabilities = np.array([0.5, 0.5], dtype=float)

    def select_action(self, random_state: np.random.RandomState) -> int:
        return int(random_state.choice(2, p=self.probabilities))

    def reward(self, action: int) -> None:
        for index in range(2):
            if index == action:
                self.probabilities[index] += self.learning_rate * (
                    1.0 - self.probabilities[index]
                )
            else:
                self.probabilities[index] *= 1.0 - self.learning_rate
        self.probabilities /= self.probabilities.sum()

    @property
    def entropy(self) -> float:
        positive = self.probabilities[self.probabilities > 1e-15]
        return float(-np.sum(positive * np.log2(positive)))


class GuidedDistributionEstimator:
    """Learning-automata estimator for a network-measure distribution."""

    def __init__(
        self,
        model: StochasticMultilayerHypergraph,
        learning_rate: float = 0.005,
        stability_threshold: float = 0.05,
        entropy_threshold: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.learning_rate = learning_rate
        self.stability_threshold = stability_threshold
        self.entropy_threshold = entropy_threshold
        self.random_state = np.random.RandomState(seed)

    def run(
        self,
        measure_name: str,
        layer: int,
        max_iterations: int = 300,
        reference_distribution: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return samples, samples per iteration, and optional KS history."""
        automata = [
            LearningAutomaton(self.learning_rate)
            for _ in range(self.model.n_nodes)
        ]
        neighbors = self._neighbor_sets()
        node_samples: list[list[float]] = [
            [] for _ in range(self.model.n_nodes)
        ]
        all_samples: list[float] = []
        samples_per_iteration: list[int] = []
        ks_history: list[float] = []

        for iteration in range(max_iterations):
            actions = [
                automaton.select_action(self.random_state)
                for automaton in automata
            ]
            weights = self.model.sample_weights(self.random_state)
            sampled_count = 0

            for node, action in enumerate(actions):
                if action != 0:
                    continue
                value = self.model.measure(
                    measure_name,
                    node,
                    layer,
                    weights,
                )
                node_samples[node].append(value)
                all_samples.append(value)
                sampled_count += 1
            samples_per_iteration.append(sampled_count)

            if reference_distribution is not None and len(all_samples) > 30:
                statistic, _ = ks_2samp(reference_distribution, all_samples)
                ks_history.append(float(statistic))
            else:
                ks_history.append(ks_history[-1] if ks_history else 1.0)

            rewarded: set[int] = set()
            for node, samples in enumerate(node_samples):
                if len(samples) < 30:
                    continue
                midpoint = len(samples) // 2
                statistic, _ = ks_2samp(
                    samples[:midpoint],
                    samples[midpoint:],
                )
                if statistic >= self.stability_threshold:
                    continue
                for neighbor in neighbors[node]:
                    if neighbor not in rewarded:
                        automata[neighbor].reward(actions[neighbor])
                        rewarded.add(neighbor)

            average_entropy = float(
                np.mean([automaton.entropy for automaton in automata])
            )
            if average_entropy < self.entropy_threshold and iteration > 30:
                missing = max_iterations - iteration - 1
                samples_per_iteration.extend([0] * missing)
                ks_history.extend([ks_history[-1]] * missing)
                break

        return (
            np.asarray(all_samples, dtype=float),
            np.asarray(samples_per_iteration, dtype=int),
            np.asarray(ks_history, dtype=float),
        )

    def _neighbor_sets(self) -> list[set[int]]:
        neighbors = [set() for _ in range(self.model.n_nodes)]
        for edges in self.model.hyperedges.values():
            for edge in edges:
                edge_set = set(edge)
                for node in edge:
                    neighbors[node].update(edge_set - {node})
        return neighbors


class UniformDistributionEstimator:
    """Uniform node-sampling baseline."""

    def __init__(
        self,
        model: StochasticMultilayerHypergraph,
        sample_fraction: float = 0.5,
        seed: int = 42,
    ) -> None:
        if not 0.0 < sample_fraction <= 1.0:
            raise ValueError("sample_fraction must be in (0, 1]")
        self.model = model
        self.sample_fraction = sample_fraction
        self.random_state = np.random.RandomState(seed)

    def run(
        self,
        measure_name: str,
        layer: int,
        max_iterations: int = 300,
        reference_distribution: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        number_to_sample = max(
            1,
            int(self.sample_fraction * self.model.n_nodes),
        )
        samples: list[float] = []
        ks_history: list[float] = []

        for _ in range(max_iterations):
            weights = self.model.sample_weights(self.random_state)
            nodes = self.random_state.choice(
                self.model.n_nodes,
                size=number_to_sample,
                replace=False,
            )
            samples.extend(
                self.model.measure(
                    measure_name,
                    int(node),
                    layer,
                    weights,
                )
                for node in nodes
            )
            if reference_distribution is not None and len(samples) > 30:
                statistic, _ = ks_2samp(reference_distribution, samples)
                ks_history.append(float(statistic))
            else:
                ks_history.append(ks_history[-1] if ks_history else 1.0)

        return (
            np.asarray(samples, dtype=float),
            np.full(max_iterations, number_to_sample, dtype=int),
            np.asarray(ks_history, dtype=float),
        )
