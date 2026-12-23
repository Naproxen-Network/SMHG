"""Recompute the Senate Kuramoto crossing and paired shifts from late coherence."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def crossing(curve, grid, target):
    """Interpolate only when the unsmoothed mean curve crosses upward once."""
    indices = np.flatnonzero((curve[:-1] < target) & (curve[1:] >= target))
    if indices.size != 1:
        return np.nan
    i = indices[0]
    return grid[i] + (grid[i + 1] - grid[i]) * (target - curve[i]) / (curve[i + 1] - curve[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "crossing_replicates.npz")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    with np.load(args.input, allow_pickle=False) as data:
        # Axes are replicate, Euler step, weight protocol and coupling.
        raw = data["coherence"]
        grid, steps, modes = data["K"], data["dt"], data["modes"]
        target, seed = float(data["target"]), int(data["seed"])

    # One draw selects complete replicates across all protocols, steps and couplings.
    n = len(raw)
    rng = np.random.Generator(np.random.PCG64(seed + 1))
    weights = rng.multinomial(n, np.full(n, 1 / n), size=args.draws) / n
    curves = np.einsum("br,rhmk->bhmk", weights, raw, optimize=False)
    boot = np.apply_along_axis(crossing, -1, curves, grid, target)
    point = np.apply_along_axis(crossing, -1, raw.mean(axis=0), grid, target)
    ref = modes.tolist().index("mean")

    out = csv.writer(sys.stdout)
    out.writerow(["dt", "protocol", "K_crossing", "lower_95", "upper_95", "delta_vs_mean",
                  "lower_95_delta", "upper_95_delta", "paired_draws_bracketed", "bootstrap_draws"])
    for h, step in enumerate(steps):
        for m, protocol in enumerate(modes):
            samples = boot[:, h, m]
            shifts = samples - boot[:, h, ref]
            out.writerow([step, protocol, point[h, m], *np.nanquantile(samples, [0.025, 0.975]),
                          point[h, m] - point[h, ref], *np.nanquantile(shifts, [0.025, 0.975]),
                          np.isfinite(shifts).sum(), len(shifts)])


if __name__ == "__main__":
    main()
