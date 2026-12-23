"""Simulate interlayer transfer and test its interaction with weight memory."""

import argparse
import csv
from pathlib import Path

import numpy as np

from simulation import MEMORY_Q, simulate


def crossings(beta, curves):
    """Interpolate the first 2% crossing within each sampled rate bracket."""
    target = 0.02
    cuts = np.empty(curves.shape[:-1])
    for index in np.ndindex(curves.shape[1:-1]):
        key = (slice(None),) + index
        sampled = np.isfinite(curves[key][0])
        x, y = beta[sampled], curves[key][:, sampled]
        if not np.isfinite(y).all() or np.any(np.diff(y, axis=1) < -1e-7):
            raise ValueError(f"Invalid activity curves for condition {index}")
        if np.any(y[:, 0] >= target) or np.any(y[:, -1] < target):
            raise ValueError(f"Unbracketed crossing for condition {index}")
        hi = (y >= target).argmax(axis=1)
        rows = np.arange(len(y))
        below, above = y[rows, hi - 1], y[rows, hi]
        cuts[key] = x[hi - 1] + (target - below) / (above - below) * (x[hi] - x[hi - 1])
    return cuts


def paired_crossings(data, weights):
    # Average trajectories within each topology, then pool entire curves
    # before interpolating. The same bootstrap weights apply to every arm.
    means = data["late_activity"].mean(axis=1, dtype=np.float64)
    pooled = np.einsum("bg,gi->bi", weights, means.reshape(len(means), -1))
    return crossings(data["beta"], pooled.reshape(-1, *means.shape[1:]))


def write_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["transfer", "quantity", "beta_estimate", "pointwise_lo", "pointwise_hi"])
        for q, label, samples in rows:
            lo, hi = np.quantile(samples[1:], [0.025, 0.975])
            writer.writerow([q, label, samples[0], lo, hi])
            if q == MEMORY_Q and label in ("two_minus_one", "difference_of_memory_effects_two_minus_one"):
                print(f"q={q} {label} = {samples[0]:.7f} [{lo:.7f}, {hi:.7f}]")


def summarize(out, onset, memory, draws):
    n = len(onset["late_activity"])
    picks = np.random.default_rng(425710).integers(n, size=(draws, n))
    counts = np.array([np.bincount(row, minlength=n) for row in picks])
    weights = np.vstack((np.ones(n), counts)) / n

    cuts = paired_crossings(onset, weights)
    rows = [("", "shared", cuts[:, 0])]
    for a, q in enumerate(onset["transfer"]):
        one, two = cuts[:, 1 + 2 * a], cuts[:, 2 + 2 * a]
        rows.extend([(q, "one_partner", one), (q, "two_partners", two),
                     (q, "two_minus_one", two - one)])
    write_table(out / "onsets.csv", rows)

    cuts = paired_crossings(memory, weights)
    shifts = cuts[:, :, 1] - cuts[:, :, 0]
    rows = []
    for k, label in enumerate(("one", "two")):
        rows.extend([(MEMORY_Q, label + "_redrawn", cuts[:, k, 0]),
                     (MEMORY_Q, label + "_persistent", cuts[:, k, 1]),
                     (MEMORY_Q, label + "_persistent_minus_redrawn", shifts[:, k])])
    for i, label in enumerate(("redrawn", "persistent")):
        rows.append((MEMORY_Q, label + "_two_minus_one", cuts[:, 1, i] - cuts[:, 0, i]))
    rows.append((MEMORY_Q, "difference_of_memory_effects_two_minus_one", shifts[:, 1] - shifts[:, 0]))
    write_table(out / "memory_contrasts.csv", rows)

    individual = crossings(memory["beta"], memory["late_activity"].mean(axis=1, dtype=np.float64))
    lowered = (individual[:, :, 1] < individual[:, :, 0]).sum(axis=0)
    print(f"Topologies with earlier onset under persistence: {lowered[0]}/{n} (one), {lowered[1]}/{n} (two)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/connectors"))
    parser.add_argument("--quick", action="store_true", help="Run a reduced demonstration")
    args = parser.parse_args()
    if args.quick:
        args.out = args.out / "quick"
        print("Quick demonstration using 3 topologies and 12 trajectories per topology.")
    args.out.mkdir(parents=True, exist_ok=True)
    onset, memory = simulate(args.quick)
    # With zero transfer the two connector arms must agree trajectory by trajectory.
    np.testing.assert_equal(onset["late_activity"][:, :, 1], onset["late_activity"][:, :, 2])
    np.savez_compressed(args.out / "onset_runs.npz", **onset)
    np.savez_compressed(args.out / "connector_memory_runs.npz", **memory)
    summarize(args.out, onset, memory, 200 if args.quick else 6000)


if __name__ == "__main__":
    main()
