"""Exploratory scan at a common nominal mean with five runs per rate."""

import numpy as np

from common import CUTOFF, FAMILIES, INITIAL, MEAN, QUORUM, RECOVERY, STEPS, WINDOW
from common import describe, draw, write_csv


GRID = np.linspace(0.005, 0.5, 22)
RUNS = 5


def simulate(incidence, sizes, nodes, family, rate, seed):
    # Preserve the original single random stream and draw order within each run.
    rng = np.random.RandomState(seed)
    n, m = incidence.shape
    state = np.zeros(n, dtype=bool)
    state[rng.choice(nodes, INITIAL, replace=False)] = True
    transpose = incidence.T
    late = []
    for step in range(STEPS):
        weights = draw(rng, family, MEAN, m)
        recover = rng.random(n) < RECOVERY
        eligible = (transpose @ state) / sizes >= QUORUM
        pressure = incidence @ (eligible * weights)
        probability = 1 - (1 - rate) ** pressure
        state = (state & ~recover) | (rng.random(n) < probability)
        if step >= STEPS - WINDOW:
            late.append(state.mean())
    return np.mean(late)


def crossing(curve):
    # The original scan used a strict cutoff and a small denominator offset.
    right = np.flatnonzero(curve > CUTOFF)
    if not len(right) or right[0] == 0:
        raise ValueError("The grid does not bracket the crossing")
    j = right[0]
    return GRID[j - 1] + (CUTOFF - curve[j - 1]) * (GRID[j] - GRID[j - 1]) / (
        curve[j] - curve[j - 1] + 1e-12
    )


def run(incidence, sizes, out):
    nodes = np.flatnonzero(np.asarray(incidence.sum(axis=1)).ravel())
    curves, thresholds = [], []
    for name in FAMILIES:
        means = []
        for j, rate in enumerate(GRID):
            sample = [simulate(incidence, sizes, nodes, name, rate, 1000 * r + j)
                      for r in range(RUNS)]
            means.append(np.mean(sample))
            p10, p90 = np.percentile(sample, [10, 90])
            curves.append(dict(family=name, beta=rate, mean_prevalence=means[-1], p10=p10, p90=p90))
        row = describe(name, MEAN, GRID, RUNS, reference="none")
        row["threshold"] = crossing(np.asarray(means))
        thresholds.append(row)
    write_csv(out / "thresholds.csv", thresholds)
    write_csv(out / "curves.csv", curves)
