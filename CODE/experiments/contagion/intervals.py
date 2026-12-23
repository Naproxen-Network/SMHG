"""Compute paired bootstrap intervals from a refined SIS scan.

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
# Stream IDs, cohort order and contrasts (label, treatment arm, reference arm).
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


def bootstrap(cohorts, beta, nodes, rng, draws):
    # Express the prevalence target in active node-steps for the pooled runs.
    target = 0.02 * 50 * int(nodes) * sum(map(len, cohorts))
    observed = crossing(sum(c.sum(axis=0) for c in cohorts), beta, target)
    samples = []
    for start in range(0, draws, BATCH):
        size = min(BATCH, draws - start)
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
    parser.add_argument("--input", type=Path, required=True, help="refined_counts.npz from run.py")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Missing {args.input}. Run --protocol refined first.")
    with np.load(args.input, allow_pickle=False) as data:
        keys = [key for _, names, _ in DESIGNS for key in names]
        if not {"nodes", "beta", *keys}.issubset(data.files):
            parser.error("Expected counts from --protocol refined.")
        arrays = {key: data[key] for key in ("nodes", "beta", *keys)}
    sizes = [arrays[k].shape[1] for k in keys]
    quick = sizes == [8] * len(keys)
    if quick:
        print("Quick demonstration only. Use full cohorts for inference.", file=sys.stderr)
    elif sizes != [1024, 384, 384, 384, 768]:
        parser.error("Expected five cohorts from a full or quick refined scan.")
    rows = [["network", "contrast", "pairs", "shift_x1000", "variance_x1e6",
             "lo95_x1000", "hi95_x1000", "lo_adjusted_x1000", "hi_adjusted_x1000"]]
    tail = 0.025 / len(NETWORKS)  # Bonferroni adjustment within each contrast
    for i, network in enumerate(NETWORKS):
        for stream, keys, contrasts in DESIGNS:
            cohorts = [arrays[k][i].astype(np.int64) for k in keys]
            rng = np.random.Generator(np.random.PCG64([20261202, stream, i]))
            try:
                point, samples = bootstrap(cohorts, arrays["beta"][i], arrays["nodes"][i],
                                           rng, 200 if quick else DRAWS)
            except ValueError as error:
                parser.error(f"{network}: {error}. Check the grid and use full cohorts.")
            for label, arm, ref in contrasts:
                shifts = 1000 * (samples[:, arm] - samples[:, ref])
                limits = np.quantile(shifts, [0.025, 0.975, tail, 1 - tail])
                values = [1000 * (point[arm] - point[ref]), shifts.var(ddof=1), *limits]
                rows.append([network, label, sum(map(len, cohorts)), *[f"{x:.9g}" for x in values]])
    csv.writer(sys.stdout, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
