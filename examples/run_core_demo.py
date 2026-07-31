"""Run a compact, data-free demonstration of the core SMHG methods."""

from __future__ import annotations

import json

import numpy as np

from smhg import (
    GuidedDistributionEstimator,
    StochasticMultilayerHypergraph,
    UniformDistributionEstimator,
    build_incidence_matrix,
    build_pairwise_projection,
    compare_distributions,
    interaction_budget_weights,
    simulate_hypergraph_kuramoto,
    simulate_hypergraph_sis,
    simulate_pairwise_kuramoto,
    simulate_pairwise_sis,
)


def main() -> None:
    model = StochasticMultilayerHypergraph(
        n_nodes=80,
        n_layers=2,
        hyperedges_per_layer=100,
        average_edge_size=4.0,
        weight_distribution="beta",
        weight_parameters=(2.0, 5.0),
        seed=42,
    )
    incidence, edge_sizes = build_incidence_matrix(
        model.hyperedges,
        model.n_nodes,
    )
    pairwise = build_pairwise_projection(model.hyperedges, model.n_nodes)

    reference = model.sample_measure_distribution(
        "hyperdegree",
        layer=0,
        iterations=60,
        seed=7,
    )
    guided_samples, guided_counts, _ = GuidedDistributionEstimator(
        model,
        seed=7,
    ).run(
        "hyperdegree",
        layer=0,
        max_iterations=50,
        reference_distribution=reference,
    )
    uniform_samples, uniform_counts, _ = UniformDistributionEstimator(
        model,
        sample_fraction=0.5,
        seed=7,
    ).run(
        "hyperdegree",
        layer=0,
        max_iterations=50,
        reference_distribution=reference,
    )

    infection_rate = 0.08
    pairwise_sis = simulate_pairwise_sis(
        pairwise,
        infection_rate=infection_rate,
        recovery_rate=0.3,
        steps=80,
        initially_infected=8,
        seed=11,
    )
    static_sis = simulate_hypergraph_sis(
        incidence,
        edge_sizes,
        infection_rate=infection_rate,
        recovery_rate=0.3,
        steps=80,
        fixed_weights=interaction_budget_weights(model.hyperedges),
        initially_infected=8,
        seed=11,
    )
    stochastic_sis = simulate_hypergraph_sis(
        incidence,
        edge_sizes,
        infection_rate=infection_rate,
        recovery_rate=0.3,
        steps=80,
        annealed_weight_distribution=model.weight_distribution,
        weight_parameters=model.weight_parameters,
        initially_infected=8,
        seed=11,
    )

    pairwise_order = simulate_pairwise_kuramoto(
        pairwise,
        coupling=4.0,
        duration=5.0,
        seed=13,
    )
    static_order = simulate_hypergraph_kuramoto(
        incidence,
        edge_sizes,
        coupling=4.0,
        duration=5.0,
        fixed_weights=interaction_budget_weights(model.hyperedges),
        seed=13,
    )
    stochastic_order = simulate_hypergraph_kuramoto(
        incidence,
        edge_sizes,
        coupling=4.0,
        duration=5.0,
        annealed_weight_distribution=model.weight_distribution,
        weight_parameters=model.weight_parameters,
        seed=13,
    )

    summary = {
        "network": {
            "nodes": model.n_nodes,
            "layers": model.n_layers,
            "hyperedges": int(
                sum(len(edges) for edges in model.hyperedges.values())
            ),
        },
        "distribution_estimation": {
            "guided": compare_distributions(reference, guided_samples),
            "uniform": compare_distributions(reference, uniform_samples),
            "guided_samples": int(guided_counts.sum()),
            "uniform_samples": int(uniform_counts.sum()),
        },
        "sis_final_prevalence": {
            "pairwise": float(pairwise_sis[-20:].mean()),
            "static_multilayer": float(static_sis[-20:].mean()),
            "stochastic_multilayer": float(stochastic_sis[-20:].mean()),
        },
        "kuramoto_final_order": {
            "pairwise": float(np.mean(pairwise_order[-10:])),
            "static_multilayer": float(np.mean(static_order[-10:])),
            "stochastic_multilayer": float(np.mean(stochastic_order[-10:])),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
