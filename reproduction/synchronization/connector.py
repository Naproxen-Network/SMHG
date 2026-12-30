"""S12.1. Early activity on two layers under three equal-capacity connectors."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numba import njit

N, GRAPHS, RUNS, STEPS = 60, 16, 256, 40
STEP_HAZARD = -np.log1p(-.18)
WITHIN = -np.log1p(-.16) * 2/7


@njit
def trajectory(edges, sizes, links, initial, recovery, attempts):
    state = initial.copy()
    pressure = np.empty(2*N)
    total = 0.
    for t in range(STEPS):
        pressure[:] = 0.
        for e in range(len(sizes)):
            members = edges[e, :sizes[e]]
            if state[members].sum()*4 >= sizes[e]:
                for v in members:
                    pressure[v] += WITHIN
        for x in range(2*N):
            for y in links[x]:
                pressure[x] += state[y]*STEP_HAZARD/links.shape[1]
        state = (state & (recovery[t] >= .3)) | (attempts[t] < pressure)
        total += state[N:].sum()
    return total/(STEPS*N)


def connector(permutations):
    """Bidirectional links in a layer-major indexing of the 120 states."""
    upper = np.stack(permutations, axis=1)
    lower = np.stack([np.argsort(v) for v in permutations], axis=1)
    return np.r_[N+upper, lower]


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    outcomes = np.empty((GRAPHS, RUNS, 3))
    for g, seed in enumerate(np.random.SeedSequence(2602043).spawn(GRAPHS)):
        rng = np.random.default_rng(seed)
        sizes = np.r_[rng.integers(3, 7, N), rng.integers(3, 7, N)]
        edges = np.zeros((len(sizes), 6), dtype=np.int64)
        for j, m in enumerate(sizes):
            edges[j, :m] = rng.choice(N, m, False) + N*(j//N)
        identity = np.arange(N)
        perm = rng.permutation(N)
        perm2 = perm[np.roll(identity, 1)]
        links = [connector([identity]), connector([perm]), connector([perm, perm2])]
        for j in range(RUNS):
            initial = np.zeros(2*N, dtype=np.bool_)
            initial[rng.choice(N, 5, False)] = True
            rec = rng.random((STEPS, 2*N))
            expo = rng.exponential(size=rec.shape)
            outcomes[g,j] = [trajectory(edges, sizes, v, initial, rec, expo) for v in links]
    np.savez_compressed(out/'connector_runs.npz', target_activity=outcomes)
    summarize(outcomes, out)


def summarize(outcomes, out):
    """Resample entire topologies jointly across all three connector designs."""
    means = outcomes.mean(axis=1)*100
    indices = np.random.default_rng(20815).integers(GRAPHS, size=(6000, GRAPHS))
    boot = means[indices].mean(axis=1)
    with (out/'connector.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['mode', 'mean_percent', 'contrast_vs_identity_pp', 'identity_lo',
                         'identity_hi', 'contrast_vs_permuted_pp', 'permuted_lo', 'permuted_hi'])
        for i, name in enumerate(['identity', 'permuted_matching', 'two_partners']):
            row = [name, means[:,i].mean()]
            for ref in (0, 1):
                row.append((means[:,i]-means[:,ref]).mean())
                row.extend(np.quantile(boot[:,i]-boot[:,ref], [.025, .975]))
            writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/synchronization"))
    run(parser.parse_args().out)
