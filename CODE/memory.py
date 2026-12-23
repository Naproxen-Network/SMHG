"""Compare independent, persistent and frozen group weights on a synthetic network."""

import csv
import sys

import numpy as np
from numba import njit

from smhg import StochasticMultilayerHypergraph, build_incidence_matrix

N, STEPS, TAIL = 200, 150, 30
MU, GAMMA, KAPPA = 2 / 7, 0.3, 1.4
BETA = np.array([.08, .10, .115, .125, .135, .145, .15, .155, .16, .165, .175, .19, .21, .24, .28])
NAMES = ("constant", "iid", "memory_1", "memory_3", "memory_6", "frozen")
RETENTION = (None, 0., np.exp(-GAMMA), np.exp(-GAMMA / 3), np.exp(-GAMMA / 6), 1.)
CONTRASTS = ((3, 0), (3, 1), (5, 0))


@njit
def weight_path(fresh, uniforms, retention):
    weights = fresh.copy()
    for t in range(1, len(weights)):
        for e in range(weights.shape[1]):
            if uniforms[t, e] < retention:
                weights[t, e] = weights[t - 1, e]
    return weights


@njit
def prevalence(ptr, members, required, inv_rate, weights, initial, recover, trials):
    """Activate groups before recovery. Use shared exponential draws for transmission."""
    state = initial.copy()
    pressure = np.zeros(N)
    late = 0.
    for t in range(STEPS):
        pressure[:] = 0.
        for e in range(len(required)):
            count = 0
            for p in range(ptr[e], ptr[e + 1]):
                count += state[members[p]]
            if count >= required[e]:
                for p in range(ptr[e], ptr[e + 1]):
                    pressure[members[p]] += weights[t, e]
        state = (state & ~recover[t]) | (trials[t] * inv_rate < pressure)
        alive = state.sum()
        if not alive:
            break
        if t >= STEPS - TAIL:
            late += alive / (TAIL * N)
    return late


def simulate(runs):
    graph = StochasticMultilayerHypergraph(N, 2, 100, average_edge_size=5, seed=99)
    incidence, sizes = build_incidence_matrix(graph.hyperedges, N)
    groups = incidence.indptr, incidence.indices, np.ceil(.25 * sizes).astype(np.int64)
    connected = np.flatnonzero(np.asarray(incidence.sum(axis=1)).ravel())
    rates = 1 / -np.log1p(-BETA)
    output = np.empty((runs, len(NAMES), len(BETA)))
    for i, seed in enumerate(np.random.SeedSequence(43086193).spawn(runs)):
        # Separate random streams keep the initial state independent of weight draws.
        events, draws, renew, _, init = [np.random.default_rng(s) for s in seed.spawn(5)]
        initial = np.isin(np.arange(N), init.choice(connected, 8, replace=False))
        recover = events.random((STEPS, N)) < GAMMA
        trials = events.exponential(size=(STEPS, N))
        uniforms = renew.random((STEPS, len(sizes)))
        fresh = draws.beta(MU * KAPPA, (1 - MU) * KAPPA, size=uniforms.shape)
        for j, rho in enumerate(RETENTION):
            weights = np.full_like(fresh, MU) if rho is None else weight_path(fresh, uniforms, rho)
            for k, inv in enumerate(rates):
                output[i, j, k] = prevalence(*groups, inv, weights, initial, recover, trials)
    return output


def crossing(curves, target):
    j = (curves >= target).argmax(axis=-1)
    if np.any(j == 0):
        raise ValueError("The transmission grid must bracket the activity target.")
    lo = np.take_along_axis(curves, (j - 1)[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(curves, j[..., None], axis=-1)[..., 0]
    return BETA[j - 1] + (target - lo) * (BETA[j] - BETA[j - 1]) / (hi - lo)


def report(values):
    n = len(values)
    rng = np.random.default_rng(81390473)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=4000)
    curves = np.einsum("br,rsg->bsg", counts, values) / n
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["prevalence", "arm", "reference", "beta_arm", "beta_ref", "delta", "lo_family", "hi_family"])
    for target in (.01, .02, .04):
        point = crossing(values.mean(axis=0), target)
        boot = crossing(curves, target)
        # Simultaneous 95% intervals for the three planned contrasts at each target.
        changes = np.column_stack([boot[:, a] - boot[:, b] for a, b in CONTRASTS])
        deltas = np.array([point[a] - point[b] for a, b in CONTRASTS])
        half = np.quantile(abs(changes - deltas).max(axis=1), .95)
        for (a, b), d in zip(CONTRASTS, deltas):
            out.writerow([target, NAMES[a], NAMES[b], point[a], point[b], d, d - half, d + half])


if __name__ == "__main__":
    report(simulate(512))
