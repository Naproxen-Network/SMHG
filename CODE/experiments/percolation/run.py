"""Reproduce station removal on the London-inspired network in Figure 4."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from smhg import StochasticMultilayerHypergraph, build_incidence_matrix


def transport_network():
    """Generate overlapping pools and route segments for Tube, Overground and DLR."""
    rng = np.random.RandomState(42)
    # Explicit pool order keeps the original station draws independent of set iteration.
    pools = (range(195), range(165, 240), [*range(37), *range(255, 300)])
    layers = {}
    for layer, (pool, routes, max_size) in enumerate(zip(pools, (12, 6, 4), (5, 5, 4))):
        segments = []
        for _ in range(routes):
            line = rng.choice(pool, size=rng.randint(5, 21), replace=False)
            for start in range(len(line) - 2):
                size = rng.randint(3, max_size + 1)
                segments.append(line[start:start + size])
        layers[layer] = segments
    return StochasticMultilayerHypergraph.from_hyperedges(300, layers)


def score_stations(network):
    """Compute all scores once, before any station is removed."""
    n = network.n_nodes
    incidence, _ = build_incidence_matrix(network.hyperedges, n)
    counts = (incidence @ incidence.T).toarray()
    np.fill_diagonal(counts, 0)
    _, vectors = np.linalg.eigh(counts)
    cec = np.abs(vectors[:, -1])
    rng = np.random.RandomState(42)
    pairs = list(combinations(network.hyperedges, 2))
    overlap = np.zeros(n)
    for _ in range(20):
        weights = network.sample_weights(rng)
        for i in range(n):
            overlap[i] += sum(network.overlap(i, a, b, weights) for a, b in pairs) / len(pairs)
    scores = dict(degree=counts.sum(axis=1), overlap=overlap / 20, cec=cec / cec.sum())
    return csr_matrix(counts > 0), scores


def fixed_orders(keys, n):
    # The file only gives priority *within* a tie at one score.
    path = Path(__file__).with_name("tie_priority.csv")
    ids, degree, overlap = np.loadtxt(path, delimiter=",", dtype=int, skiprows=1).T
    np.testing.assert_array_equal(ids, np.arange(n))
    priority = dict(degree=degree, overlap=overlap, cec=ids)
    for method in ("degree", "overlap"):
        for value in np.unique(keys[method]):
            tied = priority[method][keys[method] == value]
            np.testing.assert_array_equal(np.sort(tied), np.arange(len(tied)))
    orders = {k: np.lexsort((priority[k], -v)) for k, v in keys.items()}
    orders["random"] = np.random.RandomState(42).permutation(n)
    return orders


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def experiment(out, draws):
    network = transport_network()
    n = network.n_nodes
    graph, scores = score_stations(network)
    keys = {name: np.round(v / v.max(), 12) for name, v in scores.items()}
    orders = fixed_orders(keys, n)
    removed = n * np.arange(9) // 100
    survivors = n - removed

    @lru_cache(maxsize=None)
    def largest_component(excluded):
        # Taking the induced subgraph leaves all surviving co-members connected.
        keep = np.ones(n, dtype=bool)
        keep[list(excluded)] = False
        _, labels = connected_components(graph[keep][:, keep], directed=False)
        return np.bincount(labels).max()

    def curve(order):
        return np.array([largest_component(tuple(sorted(order[:k]))) for k in removed])

    out.mkdir(parents=True, exist_ok=True)
    ranks = [np.argsort(order) + 1 for order in orders.values()]
    write_csv(out / "rankings.csv", ["station", *scores, *("rank_" + k for k in orders)],
              zip(range(n), *scores.values(), *ranks))
    fixed = {}
    rows = []
    for name, order in orders.items():
        size = curve(order)
        fixed[name] = size / survivors
        rows.extend((p, name, value, removed[p], size[p], survivors[p])
                    for p, value in enumerate(fixed[name]))
    write_csv(out / "curves.csv", ["pct", "method", "value", "removed", "gcc_nodes", "survivors"],
              rows)

    # Use one priority permutation per draw across every score and removal budget.
    rng = np.random.default_rng(2404)
    ties = {name: np.empty((draws, len(removed))) for name in scores}
    for draw in range(draws):
        priority = rng.permutation(n)
        for name, key in keys.items():
            order = np.lexsort((priority, -key))
            ties[name][draw] = curve(order) / survivors
    write_csv(out / "paired_ties.csv", ["draw", "pct", *scores],
              ((i, p, *(v[i, p] for v in ties.values()))
               for i in range(draws) for p in range(len(removed))))

    def metrics(y):
        # Trapezoidal average over the equally spaced 0–8% grid.
        area = ((y[..., :-1] + y[..., 1:]) / 2).mean(axis=-1)
        return dict(gcc_5pct=y[..., 5], gcc_7pct=y[..., 7], gcc_8pct=y[..., 8],
                    normalized_auc_0to8pct=area)

    rows = []
    for name, curve_values in fixed.items():
        sampled = metrics(ties[name]) if name in ties else {}
        for measure, value in metrics(curve_values).items():
            if sampled:
                values = sampled[measure]
                stats = (values.mean(), values.min(), values.max())
            else:
                stats = ("", "", "")
            rows.append((name, measure, value, *stats))
    write_csv(out / "summary.csv",
              ["method", "measure", "figure_value", "tie_mean", "tie_min", "tie_max"], rows)

    comparisons = []
    for pct in (5, 7, 8):
        for method in ("degree", "cec"):
            diff = ties["overlap"][:, pct] - ties[method][:, pct]
            comparisons.append((pct, method, draws, (diff < 0).sum(), (diff == 0).sum(),
                                (diff > 0).sum()))
    write_csv(out / "paired_comparisons.csv",
              ["pct", "comparator", "draws", "overlap_lower", "equal", "overlap_higher"],
              comparisons)
    print("Largest component after 7% removal")
    for name, values in fixed.items():
        print(f"  {name:<8} {values[7]:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/percolation"))
    parser.add_argument("--quick", action="store_true", help="Demo with 10 tie orders")
    args = parser.parse_args()
    draws = 10 if args.quick else 1000
    out = args.out / "quick" if args.quick else args.out
    mode = "Demo" if args.quick else "Full experiment"
    print(f"{mode} with {draws} tie orders -> {out}")
    experiment(out, draws)


if __name__ == "__main__":
    main()
