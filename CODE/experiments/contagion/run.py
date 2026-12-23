"""Compare SIS representations, group weights and memory on six networks."""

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
FULL_RUNS = 40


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
    # Keep rate indices and random seeds consistent across scan sizes.
    indices = [0, 5, 10, 20, 30, 40, 49] if quick else list(range(len(grid)))
    runs = 4 if quick else FULL_RUNS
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


def static_crossings(path):
    """Read one interpolated static crossing per network from the full scan."""
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run --protocol representations first or supply --thresholds.")
    values = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {"network", "representation", "runs", "threshold", "status"}
        if not columns.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected a representation thresholds CSV at {path}")
        for row in reader:
            if row["representation"] != "static_ml":
                continue
            name = row["network"]
            if name in values or row["status"] != "interpolated" or row["runs"] != str(FULL_RUNS):
                raise ValueError(f"Expected one full, interpolated static crossing for {name}")
            value = float(row["threshold"])
            if not 0 < value < 1:
                raise ValueError(f"Invalid static crossing for {name}")
            values[name] = value
    if set(values) != set(NETWORKS):
        raise ValueError(f"Expected static crossings for all six networks in {path}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("representations", "paired", "refined"),
                        default="representations", help="The paired and refined scans need C++17")
    parser.add_argument("--thresholds", type=Path,
                        help="Full representation scan CSV for paired or refined grids (default OUT/thresholds.csv)")
    parser.add_argument("--quick", action="store_true", help="Reduced scan in OUT/quick/")
    parser.add_argument("--out", type=Path, default=Path("results/contagion"))
    parser.add_argument("--jobs", type=int, default=3, help="Parallel networks")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.protocol == "representations" and args.thresholds:
        parser.error("--thresholds applies only to paired and refined scans")
    out = args.out / "quick" if args.quick else args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.protocol != "representations":
        from paired import run
        crossings = None
        if args.thresholds or not args.quick:
            try:
                crossings = static_crossings(args.thresholds or out / "thresholds.csv")
            except (OSError, ValueError) as error:
                parser.error(str(error))
        run(out, args.protocol == "refined", args.quick, args.jobs, crossings)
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
