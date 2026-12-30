"""Extend Fig. 4D on its original London-inspired route-segment reconstruction.

Run with Python, NumPy, SciPy and Matplotlib from any directory.
legacy_tie_order.csv preserves the original NumPy argsort tie priority.
"""

import csv
from functools import lru_cache
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
import fig_percolation as original


def write_rows(name, fields, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def score_and_rank(network):
    n = network.n
    # Preserve every archived route segment, including repeated station pairs.
    counts = np.zeros((n, n), dtype=int)
    for layer, edges in network.hyperedges.items():
        archived = CODE / "saved_networks" / "Multi-HG-London-Transport" / f"layer{layer}.txt"
        assert edges == [tuple(map(int, line.split())) for line in archived.read_text().splitlines()]
        for members in edges:
            counts[np.ix_(members, members)] += 1
    np.fill_diagonal(counts, 0)
    eigvals, eigvecs = np.linalg.eigh(counts)
    # The largest eigenvalue is simple even though the graph contains isolates.
    assert eigvals[-1] - eigvals[-2] > 1e-8
    cec = abs(eigvecs[:, -1])
    cec /= cec.sum()
    residual = np.einsum("ij,j->i", counts, cec) - eigvals[-1] * cec
    assert np.max(abs(residual)) < 1e-10
    scores = {
        "degree": original.compute_degree_pw(network.hyperedges, n),
        "overlap": original.compute_overlap_mc(network, n_mc=20, seed=42),
        "cec": cec,
    }
    assert np.array_equal(scores["degree"], counts.sum(axis=1))
    tie_orders = np.loadtxt(HERE / "legacy_tie_order.csv", delimiter=",", skiprows=1, dtype=int)
    assert np.array_equal(np.sort(tie_orders, axis=0), np.tile(np.arange(n)[:, None], (1, 2)))
    priorities = {
        "degree": np.argsort(tie_orders[:, 0]),
        "overlap": np.argsort(tie_orders[:, 1]),
        "cec": np.arange(n),
    }
    # Treat numerical roundoff as a tie; retain unrounded scores for export.
    keys = {key: np.round(value / value.max(), 12) for key, value in scores.items()}
    orders = {key: np.lexsort((priorities[key], -keys[key])) for key in scores}
    orders["random"] = np.random.RandomState(42).permutation(n)
    return csr_matrix(counts > 0), scores, keys, orders


def main():
    network, _ = original.build_london_transport(seed=42)
    n = network.n
    graph, scores, keys, orders = score_and_rank(network)
    percentages = range(9)
    budget = [n * p // 100 for p in percentages]

    @lru_cache(maxsize=None)
    def component(removed):
        alive = np.ones(n, dtype=bool)
        alive[list(removed)] = False
        _, labels = connected_components(graph[alive][:, alive], directed=False)
        return int(np.bincount(labels).max())

    def counts(order):
        return np.array([component(tuple(sorted(order[:k]))) for k in budget])

    def averages(values):
        # Integral at equal 1-percentage-point increments, divided by interval width.
        return float(np.sum((values[:-1] + values[1:]) / 2) / (len(values) - 1))

    rows = []
    denominators = n - np.array(budget)
    fixed_auc = {}
    fixed = {}
    for method, order in orders.items():
        gcc = counts(order)
        values = gcc / denominators
        fixed[method] = values
        fixed_auc[method] = averages(values)
        for pct, k, size, total, value in zip(percentages, budget, gcc, denominators, values):
            assert value == original.measure_gcc(network.hyperedges, n, set(order[:k]))
            rows.append((pct, method, value, k, size, total))
    write_rows("curves.csv", ["pct", "method", "value", "removed", "gcc_nodes", "survivors"], rows)
    inverse_orders = {key: np.argsort(order) + 1 for key, order in orders.items()}
    rows = [
        [i, *[score[i] for score in scores.values()], *[rank[i] for rank in inverse_orders.values()]]
        for i in range(n)
    ]
    write_rows("rankings.csv", ["station", *scores, *[f"rank_{key}" for key in orders]], rows)

    # Share each tie-breaking permutation across the scored methods and budgets.
    # The seed-42 random-removal reference has its own fixed ordering.
    rng = np.random.default_rng(2404)
    repeats = 1000
    ensemble = {key: np.empty((repeats, len(budget))) for key in scores}
    with gzip.open(HERE / "paired_ties.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["draw", "pct", *scores])
        for replicate in range(repeats):
            priority = rng.permutation(n)
            for key in scores:
                rank = np.lexsort((priority, -keys[key]))
                ensemble[key][replicate] = counts(rank) / denominators
            for pct in percentages:
                writer.writerow([replicate, pct, *[ensemble[key][replicate, pct] for key in scores]])

    rows = []
    for method, draws in ensemble.items():
        obs = {"gcc_5pct": draws[:, 5], "gcc_7pct": draws[:, 7], "gcc_8pct": draws[:, 8],
               "normalized_auc_0to8pct": np.array([averages(row) for row in draws])}
        fixed_values = [fixed[method][5], fixed[method][7], fixed[method][8], fixed_auc[method]]
        for (metric, values), original_value in zip(obs.items(), fixed_values):
            rows.append([method, metric, original_value, np.mean(values), min(values), max(values)])
    for metric, value in zip(["gcc_5pct", "gcc_7pct", "gcc_8pct", "normalized_auc_0to8pct"],
                             [*fixed["random"][[5, 7, 8]], fixed_auc["random"]]):
        rows.append(["random", metric, value, "", "", ""])
    write_rows("summary.csv", ["method", "measure", "figure_value", "tie_mean", "tie_min", "tie_max"], rows)
    paired = []
    for pct in [5, 7, 8]:
        for key in ["degree", "cec"]:
            diff = ensemble["overlap"][:, pct] - ensemble[key][:, pct]
            paired.append([pct, key, repeats, sum(diff < 0), sum(diff == 0), sum(diff > 0)])
    write_rows("paired_comparisons.csv", ["pct", "comparator", "draws", "overlap_lower",
                                           "equal", "overlap_higher"], paired)


if __name__ == "__main__":
    main()
