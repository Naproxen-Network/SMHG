"""Reproduce Table S15 from simulated counts using only NumPy.

Each count array has axes (network, replicate, protocol, transmission rate).
Entries sum active node counts over the last 50 of 200 steps. The iid cohorts
use constant and independent Beta weights. The fixed cohorts use constant,
fresh permutation, retained permutation (probability 0.9), and frozen weights.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


NETWORKS = ("Senate", "House", "Synthetic", "BA", "WS", "ER")
DRAWS, BATCH = 12_000, 200
# Preserve the experiment's random stream IDs, cohort order and batch size.
DESIGNS = (
    (6, ("iid_a", "iid_b", "iid_c"), (("IID - constant", 1, 0),)),
    (8, ("fixed_a", "fixed_b"), (("Persistent - IID", 2, 1), ("Frozen - constant", 3, 0))),
)


def crossing(counts, beta, target):
    """Interpolate the first crossing of the 2% target along the last axis."""
    above = counts >= target
    j = above.argmax(axis=-1)
    if np.any(j == 0):
        raise ValueError("The transmission grid does not bracket every crossing")
    left = np.take_along_axis(counts, (j - 1)[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(counts, j[..., None], axis=-1)[..., 0]
    return beta[j - 1] + (target - left) / (right - left) * (beta[j] - beta[j - 1])


def bootstrap(cohorts, beta, nodes, rng):
    # Express the prevalence target in active node-steps for the pooled runs.
    target = 0.02 * 50 * int(nodes) * sum(map(len, cohorts))
    observed = crossing(sum(c.sum(axis=0) for c in cohorts), beta, target)
    samples = []
    for start in range(0, DRAWS, BATCH):
        size = min(BATCH, DRAWS - start)
        totals = np.zeros((size, *cohorts[0].shape[1:]), dtype=np.int64)
        for c in cohorts:
            # Share one resampling weight per replicate across all rates and arms.
            n = len(c)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
            totals += np.einsum("br,rag->bag", weights, c, dtype=np.int64)
        samples.append(crossing(totals, beta, target))
    return observed, np.concatenate(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "s15_counts.npz")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    sizes = [arrays[k].shape[1] for k in ("iid_a", "iid_b", "iid_c", "fixed_a", "fixed_b")]
    if sizes != [1024, 384, 384, 384, 768]:
        parser.error("Table S15 requires all five full cohorts. Run without --quick.")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["network", "contrast", "pairs", "shift_x1000", "variance_x1e6",
                  "lo95_x1000", "hi95_x1000", "lo_adjusted_x1000", "hi_adjusted_x1000"])
    tail = 0.025 / len(NETWORKS)  # Bonferroni adjustment within each contrast
    for i, network in enumerate(NETWORKS):
        for stream, keys, contrasts in DESIGNS:
            cohorts = [arrays[k][i].astype(np.int64) for k in keys]
            rng = np.random.Generator(np.random.PCG64([20261202, stream, i]))
            point, samples = bootstrap(cohorts, arrays["beta"][i], arrays["nodes"][i], rng)
            for label, arm, ref in contrasts:
                shifts = 1000 * (samples[:, arm] - samples[:, ref])
                limits = np.quantile(shifts, [0.025, 0.975, tail, 1 - tail])
                values = [1000 * (point[arm] - point[ref]), shifts.var(ddof=1), *limits]
                out.writerow([network, label, sum(map(len, cohorts)), *[f"{x:.9g}" for x in values]])


if __name__ == "__main__":
    main()
