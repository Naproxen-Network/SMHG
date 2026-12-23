"""Match post-clipping means and compare each law with constant strength."""

import numpy as np
from scipy.optimize import brentq

from common import CUTOFF, FAMILIES, INITIAL, MEAN, QUORUM, RECOVERY, STEPS, WINDOW
from common import describe, draw, law, moment, write_csv


GRID = np.arange(10, 23) / 100
RUNS, BOOTSTRAPS = 160, 3000


def calibrate(name):
    if name == "Beta":
        # The bounded law already has mean 2/7.
        return MEAN
    return brentq(lambda p: moment(law(name, p), 1) - MEAN, 0.1, 0.7)


def simulate(incidence, sizes, parameters):
    matrix = incidence.tocsr()
    transpose = matrix.T.tocsr()
    n, m = matrix.shape
    required = np.ceil(QUORUM * sizes)[:, None]
    nodes = np.flatnonzero(np.asarray(matrix.sum(axis=1)).ravel())
    streams = np.random.SeedSequence(2212017).spawn(2 + len(FAMILIES))
    init, updates, *weights = [np.random.default_rng(s) for s in streams]
    samplers = dict(zip(FAMILIES, weights))

    initial = np.zeros((n, 1, RUNS), dtype=bool)
    for r in range(RUNS):
        initial[init.choice(nodes, INITIAL, replace=False), 0, r] = True
    shape = (n, len(GRID), RUNS)
    states = {name: np.broadcast_to(initial, shape).copy() for name in parameters}
    late = {name: np.zeros(shape[1:]) for name in parameters}
    for step in range(STEPS):
        # Pair node events across rates and laws, and group draws across rates.
        recover = updates.random((n, 1, RUNS)) < RECOVERY
        trial = updates.random((n, 1, RUNS))
        for name, p in parameters.items():
            old = states[name]
            eligible = (transpose @ old.reshape(n, -1) >= required).reshape(m, len(GRID), RUNS)
            w = MEAN if name == "Constant" else draw(samplers[name], name, p, (m, 1, RUNS))
            pressure = (matrix @ (eligible * w).reshape(m, -1)).reshape(shape)
            probability = -np.expm1(np.log1p(-GRID)[None, :, None] * pressure)
            states[name] = (old & ~recover) | (trial < probability)
            if step >= STEPS - WINDOW:
                late[name] += states[name].mean(axis=0) / WINDOW
    return late


def crossing(curve):
    above = np.flatnonzero(curve >= CUTOFF)
    if not len(above) or above[0] == 0:
        return np.nan
    j = above[0]
    fraction = (CUTOFF - curve[j - 1]) / (curve[j] - curve[j - 1])
    return GRID[j - 1] + fraction * (GRID[j] - GRID[j - 1])


def run(incidence, sizes, out):
    parameters = {"Constant": MEAN, **{name: calibrate(name) for name in FAMILIES}}
    late = simulate(incidence, sizes, parameters)
    np.savez_compressed(out / "runs.npz", beta_grid=GRID, **late)

    # Resample whole replicate curves using the same indices for every law.
    indices = np.random.default_rng(62542).integers(RUNS, size=(BOOTSTRAPS, RUNS))
    curves, thresholds = [], []
    points, draws = {}, {}
    for name, sample in late.items():
        means = sample.mean(axis=1)
        curves.extend(dict(family=name, beta=b, mean_prevalence=y) for b, y in zip(GRID, means))
        points[name] = crossing(means)
        resampled = sample[:, indices].mean(axis=2)
        draws[name] = np.array([crossing(curve) for curve in resampled.T])

    for name, p in parameters.items():
        row = describe(name, p, GRID, RUNS, reference="Constant")
        delta = draws[name] - draws["Constant"]
        row.update(threshold=points[name], reference_threshold=points["Constant"],
                   delta=points[name] - points["Constant"], delta_variance=np.nanvar(delta, ddof=1))
        row["lower_95"], row["upper_95"] = np.nanquantile(draws[name], [0.025, 0.975])
        row["delta_lower_95"], row["delta_upper_95"] = np.nanquantile(delta, [0.025, 0.975])
        row.update(bootstrap_draws=BOOTSTRAPS, bracketed=np.isfinite(draws[name]).sum(),
                   paired_bracketed=np.isfinite(delta).sum())
        thresholds.append(row)
    write_csv(out / "thresholds.csv", thresholds)
    write_csv(out / "curves.csv", curves)
