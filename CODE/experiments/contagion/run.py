"""Run the six-network SIS experiments for Table 2 and Table S15."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from smhg import (
    build_incidence_matrix, build_pairwise_projection, interaction_budget_weights,
    simulate_hypergraph_sis, simulate_pairwise_sis,
)
from networks import NETWORKS, network


ARMS = ("pairwise", "single_layer", "static_ml", "smhg")


def threshold(rates, prevalence):
    """Interpolate the first rise above 2%, marking any endpoint reports."""
    above = np.flatnonzero(prevalence > 0.02)
    if not len(above):
        return rates[-1], "above_grid"
    j = above[0]
    if j == 0:
        return rates[0], "below_grid"
    low, high = prevalence[j - 1:j + 1]
    fraction = (0.02 - low) / (high - low + 1e-12)
    return rates[j - 1] + fraction * (rates[j] - rates[j - 1]), "interpolated"


def scan(name, quick):
    nodes, edges = network(name)
    projection = build_pairwise_projection(edges, nodes)
    first = build_incidence_matrix({0: edges[0]}, nodes)
    full = build_incidence_matrix(edges, nodes)
    budget = interaction_budget_weights(edges)
    grid = (np.linspace(0.001, 0.25, 50) if name in ("Senate", "House")
            else np.linspace(0.005, 0.45, 50))
    # Keep the rate indices (and hence the seeds) of the original scan.
    indices = [0, 5, 10, 20, 30, 40, 49] if quick else list(range(len(grid)))
    runs = 4 if quick else 40
    late = np.empty((len(indices), runs, len(ARMS)))
    for row, j in enumerate(indices):
        for r in range(runs):
            params = dict(infection_rate=grid[j], recovery_rate=0.3, steps=200,
                          initially_infected=10, seed=1000 * r + j)
            paths = (
                simulate_pairwise_sis(projection, **params),
                simulate_hypergraph_sis(*first, **params),
                simulate_hypergraph_sis(*full, fixed_weights=budget, **params),
                simulate_hypergraph_sis(*full, annealed_weight_distribution="beta",
                                        weight_parameters=(2, 5), **params),
            )
            late[row, r] = [path[-50:].mean() for path in paths]
    print(f"{name} completed ({runs} trajectories per rate and representation)", flush=True)
    return name, grid[indices], late


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("representations", "paired", "s15"),
                        default="representations", help="The paired and s15 scans need C++17")
    parser.add_argument("--quick", action="store_true", help="Reduced scan in OUT/quick/")
    parser.add_argument("--out", type=Path, default=Path("results/contagion"))
    parser.add_argument("--jobs", type=int, default=3, help="Parallel networks")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.out / "quick" if args.quick else args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.protocol != "representations":
        from paired import run
        run(out, args.protocol == "s15", args.quick, args.jobs)
        return
    with (out / "curves.csv").open("w", newline="") as curves, \
         (out / "thresholds.csv").open("w", newline="") as thresholds, \
         ProcessPoolExecutor(max_workers=args.jobs) as pool:
        curve, estimate = csv.writer(curves), csv.writer(thresholds)
        curve.writerow(["network", "rate", "runs", *ARMS, "smhg_sd"])
        estimate.writerow(["network", "representation", "runs", "threshold", "status"])
        for name, rates, late in pool.map(scan, NETWORKS, [args.quick] * len(NETWORKS)):
            means = late.mean(axis=1)
            for rate, row, sd in zip(rates, means, late[:, :, -1].std(axis=1)):
                curve.writerow([name, rate, late.shape[1], *row, sd])
            for arm, mean in zip(ARMS, means.T):
                estimate.writerow([name, arm, late.shape[1], *threshold(rates, mean)])


if __name__ == "__main__":
    main()
