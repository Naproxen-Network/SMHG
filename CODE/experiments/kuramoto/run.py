"""Simulate the higher-order Kuramoto model on the Senate hypergraph."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

from smhg import build_incidence_matrix


CODE = Path(__file__).resolve().parents[2]
K = np.array([2.8, 3.2, 3.5, 3.8, 4.1, 4.4])
STEPS = (0.1, 0.025, 0.0125)
MODES = ("mean", "iid", "physical")
SEED, HORIZON, TARGET = 5662718, 10, 0.3


def senate():
    """Keep all indexed nodes, including those isolated after bill sampling."""
    with np.load(CODE / "data" / "congress.npz", allow_pickle=False) as data:
        groups = np.split(data["Senate_members"], np.cumsum(data["Senate_sizes"])[:-1])
        committees = int(data["Senate_layers"][0])
        layers = {0: groups[:committees], 1: [groups[i] for i in data["Senate_sync_bills"]]}
        incidence, sizes = build_incidence_matrix(layers, int(data["Senate_nodes"]))
    matrix = incidence.tocsr()
    degree = np.maximum(np.asarray(matrix.sum(axis=1)).ravel(), 1)
    return matrix, incidence.T.tocsr(), sizes, degree


def integrate(network, initial, omega, blocks, dt, seed):
    """Solve every coupling in parallel, with one block of columns per protocol."""
    matrix, transpose, sizes, degree = network
    couplings = np.tile(K, len(MODES))[None, :]
    theta = np.broadcast_to(initial[:, None], (len(initial), couplings.size)).copy()
    rng = np.random.default_rng(seed)
    renew = round(1 / dt)
    start, stride = round(7 / dt), round(0.1 / dt)
    late = []
    for tick in range(round(HORIZON / dt)):
        z = np.exp(1j * theta)
        if tick >= start and tick % stride == 0:
            late.append(np.abs(z.mean(axis=0)))

        # Average the complex phases within each group before weighting.
        group = (transpose @ z) / sizes[:, None]
        group[:, :len(K)] *= 2 / 7
        group[:, len(K):2 * len(K)] *= rng.beta(2, 5, len(sizes))[:, None]
        group[:, 2 * len(K):] *= blocks[tick // renew, :, None]
        force = ((matrix @ group) * z.conj()).imag
        theta += dt * (omega[:, None] + couplings * force / degree[:, None])
    return np.mean(late, axis=0).reshape(len(MODES), len(K))


def simulate(replicates):
    network = senate()
    nodes, groups = network[0].shape
    raw = np.empty((replicates, len(STEPS), len(MODES), len(K)))
    for r in range(replicates):
        initial_seed, block_seed, *seeds = np.random.SeedSequence([SEED, r]).spawn(2 + len(STEPS))
        rng = np.random.default_rng(initial_seed)
        initial = rng.uniform(0, 2 * np.pi, nodes)
        omega = rng.normal(0, 0.5, nodes)
        # Physical renewal reuses the same weight path at every resolution.
        blocks = np.random.default_rng(block_seed).beta(2, 5, (HORIZON, groups))
        for j, dt in enumerate(STEPS):
            raw[r, j] = integrate(network, initial, omega, blocks, dt, seeds[j])
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/kuramoto"))
    parser.add_argument("--quick", action="store_true", help="Four-replicate demo in OUT/quick/")
    args = parser.parse_args()
    out = args.out / "quick" if args.quick else args.out
    replicates, draws = (4, 200) if args.quick else (96, 5000)
    print(f"{'Demo' if args.quick else 'Full scan'} with {replicates} replicates -> {out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    raw = simulate(replicates)
    archive = out / "crossing_replicates.npz"
    np.savez_compressed(archive, coherence=raw, K=K, dt=STEPS, modes=MODES,
                        seed=SEED, target=TARGET, T=HORIZON)
    with (out / "curves.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dt", "protocol", "K", "mean_coherence"])
        for j, step in enumerate(STEPS):
            for m, mode in enumerate(MODES):
                writer.writerows((step, mode, k, y) for k, y in zip(K, raw[:, j, m].mean(axis=0)))
    with (out / "crossing_summary.csv").open("wb") as f:
        subprocess.run([sys.executable, CODE / "sync.py", "--input", archive,
                        "--draws", str(draws)], stdout=f, check=True)


if __name__ == "__main__":
    main()
