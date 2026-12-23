"""SIS contagion and Kuramoto synchronization on SMHG representations."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def simulate_pairwise_sis(
    adjacency: sp.spmatrix,
    infection_rate: float,
    recovery_rate: float,
    steps: int,
    initially_infected: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Run discrete-time SIS dynamics on a pairwise projection."""
    number_of_nodes = adjacency.shape[0]
    random_state = np.random.RandomState(seed)
    state = np.zeros(number_of_nodes, dtype=float)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    active_nodes = np.flatnonzero(degree > 0)
    if len(active_nodes) == 0:
        return np.zeros(steps + 1)
    seeds = random_state.choice(
        active_nodes,
        min(initially_infected, len(active_nodes)),
        replace=False,
    )
    state[seeds] = 1.0
    prevalence = [float(state.mean())]

    for _ in range(steps):
        recoveries = (
            (random_state.random(number_of_nodes) < recovery_rate)
            & (state == 1)
        )
        next_state = state.copy()
        next_state[recoveries] = 0.0
        pressure = np.asarray(adjacency.dot(state)).ravel()
        infection_probability = np.clip(
            1.0 - (1.0 - infection_rate) ** pressure,
            0.0,
            1.0,
        )
        infections = (
            (next_state == 0)
            & (random_state.random(number_of_nodes) < infection_probability)
        )
        next_state[infections] = 1.0
        state = next_state
        prevalence.append(float(state.mean()))
    return np.asarray(prevalence)


def simulate_hypergraph_sis(
    incidence: sp.spmatrix,
    edge_sizes: np.ndarray,
    infection_rate: float,
    recovery_rate: float,
    steps: int,
    activation_threshold: float = 0.25,
    initially_infected: int = 5,
    fixed_weights: np.ndarray | None = None,
    annealed_weight_distribution: str | None = None,
    weight_parameters: tuple[float, ...] = (2.0, 5.0),
    seed: int = 0,
) -> np.ndarray:
    """Run threshold group contagion on a static or stochastic hypergraph.

    Group activation uses the state at the beginning of each step. Recoveries
    are applied before new infections, so a recovered node can be reinfected
    during the same step. Supplying ``annealed_weight_distribution`` resamples
    all hyperedge weights at every step.
    """
    number_of_nodes, number_of_edges = incidence.shape
    if len(edge_sizes) != number_of_edges:
        raise ValueError("edge_sizes must match the incidence matrix")
    if fixed_weights is not None and len(fixed_weights) != number_of_edges:
        raise ValueError("fixed_weights must match the incidence matrix")
    if (
        fixed_weights is not None
        and annealed_weight_distribution is not None
    ):
        raise ValueError("choose fixed or annealed weights, not both")

    random_state = np.random.RandomState(seed)
    static_weights = (
        np.ones(number_of_edges, dtype=float)
        if fixed_weights is None
        else np.asarray(fixed_weights, dtype=float)
    )
    state = np.zeros(number_of_nodes, dtype=float)
    degree = np.asarray(incidence.sum(axis=1)).ravel()
    active_nodes = np.flatnonzero(degree > 0)
    if len(active_nodes) == 0:
        return np.zeros(steps + 1)
    seeds = random_state.choice(
        active_nodes,
        min(initially_infected, len(active_nodes)),
        replace=False,
    )
    state[seeds] = 1.0
    prevalence = [float(state.mean())]

    for _ in range(steps):
        weights = (
            _sample_edge_weights(
                random_state,
                annealed_weight_distribution,
                weight_parameters,
                number_of_edges,
            )
            if annealed_weight_distribution is not None
            else static_weights
        )
        recoveries = (
            (random_state.random(number_of_nodes) < recovery_rate)
            & (state == 1)
        )
        next_state = state.copy()
        next_state[recoveries] = 0.0
        infected_fraction = (
            np.asarray(incidence.T.dot(state)).ravel() / edge_sizes
        )
        active_edges = (infected_fraction >= activation_threshold).astype(float)
        pressure = np.asarray(
            incidence.dot(active_edges * weights)
        ).ravel()
        infection_probability = np.clip(
            1.0 - (1.0 - infection_rate) ** pressure,
            0.0,
            1.0,
        )
        infections = (
            (next_state == 0)
            & (random_state.random(number_of_nodes) < infection_probability)
        )
        next_state[infections] = 1.0
        state = next_state
        prevalence.append(float(state.mean()))
    return np.asarray(prevalence)


def simulate_pairwise_kuramoto(
    adjacency: sp.spmatrix,
    coupling: float,
    duration: float = 10.0,
    time_step: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """Run degree-normalized Kuramoto dynamics on a pairwise projection."""
    number_of_nodes = adjacency.shape[0]
    random_state = np.random.RandomState(seed)
    phase = random_state.uniform(0.0, 2.0 * np.pi, number_of_nodes)
    natural_frequency = random_state.standard_normal(number_of_nodes) * 0.5
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    safe_degree = np.maximum(degree, 1.0)
    number_of_steps = int(duration / time_step)
    order_parameter = np.empty(number_of_steps)

    for step in range(number_of_steps):
        order_parameter[step] = abs(np.mean(np.exp(1j * phase)))
        sine, cosine = np.sin(phase), np.cos(phase)
        interaction = (
            adjacency.dot(sine) * cosine
            - adjacency.dot(cosine) * sine
        )
        phase += time_step * (
            natural_frequency + coupling * interaction / safe_degree
        )
    return order_parameter


def simulate_hypergraph_kuramoto(
    incidence: sp.spmatrix,
    edge_sizes: np.ndarray,
    coupling: float,
    duration: float = 10.0,
    time_step: float = 0.1,
    fixed_weights: np.ndarray | None = None,
    annealed_weight_distribution: str | None = None,
    weight_parameters: tuple[float, ...] = (2.0, 5.0),
    seed: int = 0,
) -> np.ndarray:
    """Run incidence-normalized higher-order Kuramoto dynamics."""
    number_of_nodes, number_of_edges = incidence.shape
    if len(edge_sizes) != number_of_edges:
        raise ValueError("edge_sizes must match the incidence matrix")
    if fixed_weights is not None and len(fixed_weights) != number_of_edges:
        raise ValueError("fixed_weights must match the incidence matrix")
    if (
        fixed_weights is not None
        and annealed_weight_distribution is not None
    ):
        raise ValueError("choose fixed or annealed weights, not both")

    random_state = np.random.RandomState(seed)
    phase = random_state.uniform(0.0, 2.0 * np.pi, number_of_nodes)
    natural_frequency = random_state.standard_normal(number_of_nodes) * 0.5
    static_weights = (
        np.ones(number_of_edges, dtype=float)
        if fixed_weights is None
        else np.asarray(fixed_weights, dtype=float)
    )
    inverse_edge_sizes = 1.0 / np.maximum(edge_sizes, 1.0)
    incidence_csr = incidence.tocsr()
    incidence_transpose = incidence.T.tocsr()
    node_incidence = np.asarray(
        incidence_csr.dot(np.ones(number_of_edges))
    ).ravel()
    safe_node_incidence = np.maximum(node_incidence, 1.0)
    number_of_steps = int(duration / time_step)
    order_parameter = np.empty(number_of_steps)

    for step in range(number_of_steps):
        order_parameter[step] = abs(np.mean(np.exp(1j * phase)))
        weights = (
            _sample_edge_weights(
                random_state,
                annealed_weight_distribution,
                weight_parameters,
                number_of_edges,
            )
            if annealed_weight_distribution is not None
            else static_weights
        )
        sine, cosine = np.sin(phase), np.cos(phase)
        edge_sine = np.asarray(incidence_transpose.dot(sine)).ravel()
        edge_cosine = np.asarray(incidence_transpose.dot(cosine)).ravel()
        effective_weights = weights * inverse_edge_sizes
        node_sine = np.asarray(
            incidence_csr.dot(edge_sine * effective_weights)
        ).ravel()
        node_cosine = np.asarray(
            incidence_csr.dot(edge_cosine * effective_weights)
        ).ravel()
        interaction = node_sine * cosine - node_cosine * sine
        phase += time_step * (
            natural_frequency
            + coupling * interaction / safe_node_incidence
        )
    return order_parameter


def _sample_edge_weights(
    random_state: np.random.RandomState,
    distribution: str,
    parameters: tuple[float, ...],
    size: int,
) -> np.ndarray:
    if distribution == "beta":
        return random_state.beta(*parameters, size=size)
    if distribution == "exponential":
        return random_state.exponential(parameters[0], size=size)
    if distribution == "uniform":
        return random_state.uniform(0.0, 1.0, size=size)
    raise ValueError(f"unsupported weight distribution: {distribution}")
