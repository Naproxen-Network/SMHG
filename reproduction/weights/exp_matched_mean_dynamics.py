"""Paired threshold-contagion controls on fixed synthetic and Senate incidence.

The three weight modes have the same expected strength on every hyperedge.
The two random modes also share the Beta(2,5) marginal distribution. A
persistent weight is kept with probability 0.9 at each step and otherwise
refreshed independently. Dynamic random numbers are shared across conditions.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.special import hyp1f1


CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from core.exp_dynamics import build_incidence  # noqa: E402
from core.senate_loader import build_senate_smhg  # noqa: E402
from core.smhg_model import SMHG  # noqa: E402


RUNS = 96
STEPS = 200
FINAL_WINDOW = 50
N_INITIAL = 10
GAMMA = 0.3
THETA = 0.25
MEAN = 2 / 7
KEEP = 0.9
CROSSING = 0.02
REACH = 0.10
MODES = ('constant', 'iid', 'persistent')
BOOTSTRAPS = 2000


def simulate(incidence, sizes, grid, seed, modes=MODES):
    """Return run-level outcomes. State and update arrays share seed order."""
    b = incidence.tocsr().astype(np.float32)
    bt = b.T.tocsr()
    n, m = b.shape
    shape = (n, len(grid), RUNS)
    seeds_rng, update_rng, weight_rng, keep_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    )
    active_nodes = np.flatnonzero(np.asarray(b.sum(axis=1)).ravel())
    initial = np.zeros((n, RUNS), dtype=bool)
    for run in range(RUNS):
        positions = seeds_rng.choice(active_nodes, size=N_INITIAL, replace=False)
        initial[positions, run] = True
    state = {mode: np.broadcast_to(initial[:, None, :], shape) for mode in modes}
    late = {mode: np.zeros(shape[1:]) for mode in modes}
    # A non-crossing run is capped at the first step beyond the observation window.
    first = {mode: np.full(shape[1:], STEPS + 1, dtype=int) for mode in modes}
    minimum = np.ceil(THETA * sizes).astype(np.float32)[:, None]
    log_no_tx = np.log1p(-grid).astype(np.float32)[None, :, None]
    persistence = None
    for t in range(1, STEPS + 1):
        recovery = update_rng.random((n, 1, RUNS), dtype=np.float32) < GAMMA
        target = update_rng.random((n, 1, RUNS), dtype=np.float32)
        fresh = weight_rng.beta(2, 5, (m, RUNS)).astype(np.float32)
        if 'persistent' in modes:
            if persistence is None:
                persistence = fresh
            else:
                kept = keep_rng.random((m, RUNS), dtype=np.float32) < KEEP
                persistence = np.where(kept, persistence, fresh)
        weights = {'constant': MEAN, 'iid': fresh, 'persistent': persistence}
        for mode in modes:
            old = state[mode]
            active = (bt @ old.reshape(n, -1) >= minimum).reshape(m, len(grid), RUNS)
            w = weights[mode]
            group_pressure = active * (w if mode == 'constant' else w[:, None, :])
            total = (b @ group_pressure.reshape(m, -1).astype(np.float32, copy=False)).reshape(shape)
            new = (old & ~recovery) | (target < -np.expm1(log_no_tx * total))
            state[mode] = new
            prevalence = new.mean(axis=0)
            np.copyto(first[mode], t, where=(first[mode] == STEPS + 1) & (prevalence >= REACH))
            if t > STEPS - FINAL_WINDOW:
                late[mode] += prevalence / FINAL_WINDOW
    return {
        mode: {
            'late_prevalence': late[mode],
            'terminal_survival': state[mode].any(axis=0).astype(float),
            'ever_reached_10_percent': (first[mode] <= STEPS).astype(float),
            'restricted_first_10_percent_step': first[mode],
        }
        for mode in modes
    }


def crossing(grid, curve):
    # Keep unbracketed operational estimates separate from actual crossings.
    above = np.flatnonzero(curve >= CROSSING)
    if not len(above) or not above[0]:
        return None
    right = above[0]
    left = right - 1
    fraction = (CROSSING - curve[left]) / (curve[right] - curve[left])
    return float(grid[left] + fraction * (grid[right] - grid[left]))


def interval(values):
    return np.quantile(values, (0.025, 0.975)).tolist()


def paired_point_comparison(left, right, bootstrap):
    """Compare run-level values, with positive sign indicating left minus right."""
    return {
        metric: {'difference': float(np.mean(delta)), 'ci95': interval(delta[bootstrap].mean(axis=1))}
        for metric in left
        for delta in (left[metric] - right[metric],)
    }


def get_point(stats, index):
    return {metric: values[index] for metric, values in stats.items()}


def summarize(grid, focus, outcomes, bootstrap):
    index = int(np.flatnonzero(np.isclose(grid, focus))[0])
    threshold_draws = {}
    modes = {}
    for mode, measures in outcomes.items():
        late = measures['late_prevalence']
        threshold = crossing(grid, late.mean(axis=1))
        sampled_curves = late[:, bootstrap].mean(axis=2).T
        threshold_draws[mode] = [crossing(grid, curve) for curve in sampled_curves]
        valid = [x for x in threshold_draws[mode] if x is not None]
        modes[mode] = {
            'mean_late_prevalence_curve': late.mean(axis=1).tolist(),
            'threshold': threshold,
            'threshold_ci95': interval(valid) if valid else None,
            'threshold_bootstraps_bracketed': len(valid),
            'at_focus': {metric: float(v[index].mean()) for metric, v in measures.items()},
        }
    contrasts = {}
    for left, right in (('iid', 'constant'), ('persistent', 'iid')):
        a = modes[left]['threshold']
        b = modes[right]['threshold']
        paired_draws = [x - y for x, y in zip(threshold_draws[left], threshold_draws[right])
                        if x is not None and y is not None]
        contrasts[f'{left}_minus_{right}'] = {
            'threshold': {'difference': a - b if a is not None and b is not None else None,
                          'ci95': interval(paired_draws) if paired_draws else None,
                          'paired_bootstraps_bracketed': len(paired_draws)},
            'at_focus': paired_point_comparison(get_point(outcomes[left], index),
                                                get_point(outcomes[right], index), bootstrap),
        }
    return {'beta': grid.tolist(), 'focus_beta': focus, 'modes': modes, 'paired_contrasts': contrasts}


def permute_senate_alignment(hyperedges, n, seed):
    """Permute common-node counterparts only, preserving both active node sets."""
    active = [set().union(*map(set, layer)) for layer in hyperedges.values()]
    common = np.array(sorted(active[0].intersection(active[1])))
    rng = np.random.default_rng(seed)
    mapping = np.arange(n)
    mapping[common] = rng.permutation(common)
    rewired = {0: hyperedges[0], 1: [tuple(mapping[v] for v in e) for e in hyperedges[1]]}
    return rewired, int(np.sum(mapping != np.arange(n)))


def fixed_active_set_variance():
    """Check the analytic exposure variance with four always-active groups."""
    groups, window, trials = 4, 50, 20_000
    seed = 26138
    fresh_rng, keep_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    )
    totals = {mode: np.zeros(trials) for mode in ('iid', 'persistent')}
    for step in range(window):
        fresh = fresh_rng.beta(2, 5, (trials, groups))
        if step == 0:
            retained = fresh
        else:
            kept = keep_rng.random((trials, groups)) < KEEP
            retained = np.where(kept, retained, fresh)
        totals['iid'] += fresh.sum(axis=1)
        totals['persistent'] += retained.sum(axis=1)
    result = {}
    for mode, retention in (('iid', 0.0), ('persistent', KEEP)):
        lag = np.arange(1, window)
        factor = 1 + 2 * np.sum((1 - lag / window) * retention ** lag)
        beta_var = 2 * 5 / (7 ** 2 * 8)
        exposure = totals[mode] / window
        result[mode] = {
            'estimated_mean': float(exposure.mean()),
            'estimated_variance': float(exposure.var(ddof=1)),
            'exact_variance': float(groups * beta_var * factor / window),
        }
    return {'n_groups': groups, 'window_steps': window, 'trials': trials,
            'seed': seed, 'exact_mean': groups * MEAN, 'weight_modes': result}


def main():
    synth = SMHG(300, 2, 200, avg_size=6, seed=99)
    senate, _ = build_senate_smhg(seed=42, max_edges_per_layer=650)
    networks = (
        ('synthetic', synth, (0.08, 0.10, 0.105, 0.110, 0.115, 0.120, 0.125,
                              0.130, 0.135, 0.140, 0.150, 0.170, 0.195), 0.125, 5571),
        ('senate', senate, (0.030, 0.035, 0.040, 0.043, 0.046, 0.048, 0.050,
                            0.052, 0.054, 0.057, 0.060, 0.065, 0.075), 0.052, 5572),
    )
    bootstrap = np.random.default_rng(125).integers(RUNS, size=(BOOTSTRAPS, RUNS))
    output = {
        'settings': {
            'versions': {'numpy': np.__version__, 'scipy': scipy.__version__},
            'steps': STEPS, 'runs': RUNS, 'initial_active_count': N_INITIAL,
            'gamma': GAMMA, 'theta': THETA, 'late_window': FINAL_WINDOW,
            'operational_prevalence_cutoff': CROSSING, 'reach_fraction': REACH,
            'uncrossed_restriction_step': STEPS + 1, 'weight_mean': MEAN,
            'weight_law': 'Beta(2,5)', 'persistence_keep_probability': KEEP,
            'paired_bootstraps': BOOTSTRAPS,
        },
        'networks': {},
        'fixed_active_set_exposure_variance': fixed_active_set_variance(),
    }
    for name, network, beta, focus, seed in networks:
        grid = np.array(beta)
        incidence, sizes = build_incidence(network.hyperedges, network.n)
        print(f'Running {name}: {network.n} nodes, {len(sizes)} groups', flush=True)
        outcomes = simulate(incidence, sizes, grid, seed)
        report = summarize(grid, focus, outcomes, bootstrap)
        report['nodes'] = network.n
        report['edges_by_layer'] = list(map(len, network.hyperedges.values()))
        report['simulation_seed'] = seed
        output['networks'][name] = report
        print(json.dumps(report['paired_contrasts']), flush=True)
        terms = (1, 4, 16)
        log_failure = np.log1p(-focus)
        report['fixed_active_set_prediction'] = {
            str(k): {
                'iid': float(1 - hyp1f1(2, 7, log_failure) ** k),
                'constant': float(-np.expm1(k * MEAN * log_failure)),
            }
            for k in terms
        }
    # Reuse the original (aligned) Senate simulation at its focus rate.
    senate_grid = np.array(networks[1][2])
    senate_focus = output['networks']['senate']['focus_beta']
    senate_seed = output['networks']['senate']['simulation_seed']
    perm_seed = 5713
    layers, altered = permute_senate_alignment(senate.hyperedges, senate.n, perm_seed)
    aligned_index = int(np.flatnonzero(np.isclose(senate_grid, senate_focus))[0])
    perm_incidence, perm_sizes = build_incidence(layers, senate.n)
    print('Running Senate replica alignment control', flush=True)
    permuted = simulate(perm_incidence, perm_sizes, np.array([senate_focus]), senate_seed, modes=('iid',))
    paired = paired_point_comparison(get_point(permuted['iid'], 0),
                                     get_point(outcomes['iid'], aligned_index), bootstrap)
    output['senate_alignment_control'] = {
        'beta': senate_focus, 'weight_mode': 'iid', 'permutation_seed': perm_seed,
        'changed_common_node_counterparts': altered, 'permuted_minus_observed': paired,
    }
    dest = Path(__file__).with_name('matched_mean_dynamics.json')
    dest.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(dest, flush=True)


if __name__ == '__main__':
    main()
