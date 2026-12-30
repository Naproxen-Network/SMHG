"""Simulate and summarize the expanded variance-by-memory grid for Fig. 7(c).

Run with --simulate to generate all 63 weight conditions and the deterministic
reference. The original 15 conditions reuse the same innovations and replicate
indices. Running without --simulate recomputes the intervals from the archive.
"""

import argparse
import json

import numpy as np

from phase import (BETA, BOOTSTRAPS, BOOTSTRAP_SEED, DYNAMICS_SEED,
                            GAMMA, INITIAL, KAPPAS, MU, OUT, RHO, RUNS,
                            SETTINGS as ORIGINAL_SETTINGS, STEPS, TAIL, THETA,
                            TOPOLOGY_SEED, crossings, simulate)

CONCENTRATIONS = (35., 14., 7., 4., 3., 2., 1.4)
MEMORY = (0., 1/6, 1/3, 2/3, 1., 2., 3., 6., np.inf)
RETENTION = (0., np.exp(-6 * GAMMA), RHO[1], np.exp(-1.5 * GAMMA),
             RHO[2], np.exp(-GAMMA / 2), RHO[3], np.exp(-GAMMA / 6), 1.)
CONDITIONS = [(None, 0.)] + [(k, r) for k in CONCENTRATIONS for r in RETENTION]
# Append new families *after* the old families so all old innovations are reproduced.
DRAW_ORDER = [*KAPPAS, *(k for k in CONCENTRATIONS if k not in KAPPAS)]
ARCHIVE = OUT / 'dense_phase_runs.npz'
SUMMARY = OUT / 'dense_phase.json'


def summarize():
    with np.load(ARCHIVE) as data:
        results = data['phase']
        np.testing.assert_array_equal(data['beta'], BETA)
    if results.shape != (RUNS, len(CONDITIONS), len(BETA)):
        raise ValueError('Unexpected number of paired runs, conditions or transmission rates.')
    old_indices = [CONDITIONS.index(condition) for condition in ORIGINAL_SETTINGS]
    with np.load(OUT / 'phase_runs.npz') as original:
        np.testing.assert_array_equal(results[:, old_indices, :], original['phase'])

    thresholds = crossings(results.mean(axis=0))
    shifts = thresholds - thresholds[0]
    weights = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        RUNS, np.full(RUNS, 1 / RUNS), size=BOOTSTRAPS)
    curves = np.einsum('br,rsg->bsg', weights, results, optimize=False) / RUNS
    boot_thresholds = crossings(curves)
    if not np.all(np.isfinite(boot_thresholds)):
        raise ValueError('The rate grid must bracket every bootstrap crossing.')
    boot_shifts = boot_thresholds - boot_thresholds[:, [0]]
    halfwidth = np.quantile(np.max(np.abs(boot_shifts[:, 1:] - shifts[1:]), axis=1), .95)
    threshold_ci = np.quantile(boot_thresholds, [.025, .975], axis=0).T
    shift_ci = np.quantile(boot_shifts, [.025, .975], axis=0).T

    cells = []
    for index, (k, retention) in enumerate(CONDITIONS):
        delta = shifts[index]
        margin = halfwidth if k is not None else 0.
        cells.append(dict(
            kappa=k, retention=retention,
            variance=MU * (1 - MU) / (k + 1) if k is not None else 0.,
            theta=thresholds[index], theta_ci=threshold_ci[index].tolist(),
            delta=delta, delta_ci=shift_ci[index].tolist(),
            simultaneous_ci=[delta - margin, delta + margin],
        ))
    protocol = dict(weight_mean=MU, gamma=GAMMA, theta=THETA, initial=INITIAL,
                    runs=RUNS, steps=STEPS, late_window=TAIL, grid=BETA.tolist(),
                    cutoff=.02, topology_seed=TOPOLOGY_SEED, seed=DYNAMICS_SEED,
                    bootstrap_seed=BOOTSTRAP_SEED, bootstrap_B=BOOTSTRAPS,
                    kappa=CONCENTRATIONS, retention=RETENTION,
                    memory_gamma_tau=[float(x) if np.isfinite(x) else 'frozen' for x in MEMORY],
                    original_conditions_reproduced=len(old_indices)-1)
    report = dict(protocol=protocol, phase=cells, simultaneous_threshold_halfwidth=halfwidth)
    SUMMARY.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate', action='store_true')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.simulate:
        simulate(output=ARCHIVE, settings=CONDITIONS, secondary=[], kappa_order=DRAW_ORDER,
                 workers=args.workers)
    result = summarize()
    print(f'{len(CONDITIONS)-1} contrasts, simultaneous margin '
          f'{result["simultaneous_threshold_halfwidth"]:.6f}', flush=True)
