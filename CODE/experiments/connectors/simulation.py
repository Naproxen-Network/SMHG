"""Paired activation trajectories on two synthetic group layers."""

import numpy as np
from numba import njit, prange

N = 60  # states and groups per layer
STEPS, LAST = 200, 50
MEAN = 2 / 7
RETENTION = 0.9
MEMORY_Q = 0.18
BETA = np.arange(1, 40) / 200
MEMORY_BETA = np.arange(8, 24) / 200
# Transfer probability and the sampled transmission bracket for each connector.
BRACKETS = np.array([
    [0.000, 0.110, 0.195],
    [0.045, 0.095, 0.175],
    [0.090, 0.080, 0.165],
    [0.135, 0.065, 0.145],
    [0.180, 0.050, 0.125],
    [0.270, 0.025, 0.105],
    [0.360, 0.005, 0.085],
])


def draw_graph(seed):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(3, 7, 2 * N)
    edges = np.zeros((2 * N, 6), dtype=np.int64)
    for e, size in enumerate(sizes):
        edges[e, :size] = rng.choice(N, size, replace=False) + N * (e // N)

    # A cyclic shift gives each state a distinct second partner. Both links
    # are reciprocal. Merge only the first matching for the shared-state arm.
    perm = rng.permutation(N)
    partners = np.column_stack([np.r_[N + p, np.argsort(p)] for p in (perm, np.roll(perm, 1))])
    merged = edges.copy()
    for e in range(N, 2 * N):
        merged[e, :sizes[e]] = partners[edges[e, :sizes[e]], 0]
    return edges, merged, sizes, partners


@njit
def weight_paths(quantiles):
    fresh = np.empty((STEPS, 2 * N))
    kept = np.empty_like(fresh)
    for t in range(STEPS):
        for layer in range(2):
            groups = slice(layer * N, (layer + 1) * N)
            fresh[t, groups] = np.random.permutation(quantiles)
            if t == 0 or np.random.random() >= RETENTION:
                kept[t, groups] = fresh[t, groups]
            else:
                kept[t, groups] = kept[t - 1, groups]
    return fresh, kept


@njit
def trajectory(edges, sizes, partners, degree, cross_rate, within_rate,
               initial, survives, attempts, weights):
    """Return mean activity over the last 50 synchronous updates."""
    n = N if degree == 0 else 2 * N
    state = initial[:n].copy()
    next_state = np.empty_like(state)
    pressure = np.empty(n)
    total = 0
    for t in range(STEPS):
        pressure[:] = 0
        for e in range(len(sizes)):
            active = 0
            quorum = (sizes[e] + 3) // 4
            for j in range(sizes[e]):
                active += state[edges[e, j]]
                if active == quorum:
                    for k in range(sizes[e]):
                        pressure[edges[e, k]] += weights[t, e]
                    break

        live = 0
        for i in range(n):
            cross = 0
            for j in range(degree):
                cross += state[partners[i, j]]
            # A unit exponential threshold implements the product of escapes.
            hazard = within_rate * pressure[i] + cross_rate * cross
            next_state[i] = (state[i] and survives[t, i]) or attempts[t, i] < hazard
            live += next_state[i]
        if live == 0:
            break
        state, next_state = next_state, state
        if t >= STEPS - LAST:
            total += live
    return total / (LAST * n)


@njit(parallel=True)
def scan(edges, merged, sizes, partners, seeds, weight_seeds, brackets, quantiles, onset, memory):
    unit = np.ones((STEPS, 2 * N))
    for run in prange(len(seeds)):
        np.random.seed(seeds[run])
        initial = np.zeros(2 * N, dtype=np.bool_)
        initial[np.random.choice(N, 5, replace=False)] = True
        survives = np.random.random((STEPS, 2 * N)) >= 0.3
        attempts = np.random.exponential(1., size=(STEPS, 2 * N))

        for b, beta in enumerate(BETA):
            within = -np.log1p(-beta) * MEAN
            if 0.04 <= beta <= 0.12:
                onset[run, 0, b] = trajectory(merged, sizes, partners, 0, 0., within,
                                              initial, survives, attempts, unit)
            for a in range(len(brackets)):
                q, low, high = brackets[a]
                if low <= beta <= high:
                    for degree in (1, 2):
                        onset[run, 2 * a + degree, b] = trajectory(
                            edges, sizes, partners, degree, -np.log1p(-q) / degree,
                            within, initial, survives, attempts, unit)

        np.random.seed(weight_seeds[run])
        paths = weight_paths(quantiles)
        for b, beta in enumerate(MEMORY_BETA):
            for degree in (1, 2):
                for policy in range(2):
                    memory[run, degree - 1, policy, b] = trajectory(
                        edges, sizes, partners, degree, -np.log1p(-MEMORY_Q) / degree,
                        -np.log1p(-beta), initial, survives, attempts, paths[policy])


def simulate(quick):
    graphs, runs = (3, 12) if quick else (16, 128)
    brackets = BRACKETS[[0, 4, 6]] if quick else BRACKETS
    onset = np.full((graphs, runs, 1 + 2 * len(brackets), len(BETA)), np.nan, dtype=np.float32)
    memory = np.empty((graphs, runs, 2, 2, len(MEMORY_BETA)), dtype=np.float32)
    quantiles = ((np.arange(N) + 0.5) / N) ** 2.5  # Beta(0.4, 1) midpoint quantiles
    quantiles += MEAN - quantiles.mean()
    seeds = [np.random.SeedSequence(s).spawn(graphs) for s in (2602043, 640381, 710422)]
    for g, (topology, events, weights) in enumerate(zip(*seeds)):
        scan(*draw_graph(topology), events.generate_state(runs), weights.generate_state(runs),
             brackets, quantiles, onset[g], memory[g])
        print(f"Topology {g + 1}/{graphs} complete", flush=True)
    return (dict(late_activity=onset, beta=BETA, transfer=brackets[:, 0]),
            dict(late_activity=memory, beta=MEMORY_BETA, transfer=MEMORY_Q,
                 retention=RETENTION, weights=quantiles))
