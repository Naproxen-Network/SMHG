"""Paired repeat of Fig. 7 with the actual mean of each clipped sampler fixed."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import beta as beta_law, gamma, lognorm, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core.exp_dynamics import build_incidence
from core.smhg_model import SMHG
from exp_matched_mean_dynamics import crossing

MEAN = 2 / 7
GRID = np.arange(10, 23, dtype=float) / 100
RUNS, STEPS, WINDOW = 160, 150, 30
FAMILIES = ('Constant', 'Beta', 'Gamma', 'Lognormal', 'Normal')


def law(name, location):
    if name == 'Beta':
        return beta_law(7 * location, 7 * (1 - location))
    if name == 'Gamma':
        return gamma(2, scale=location / 2)
    if name == 'Lognormal':
        return lognorm(0.6, scale=location * np.exp(-0.6 ** 2 / 2))
    if name == 'Normal':
        return norm(location, 0.15)
    raise ValueError(name)


def clipped_moment(distribution, degree):
    # Tail integral E[Y^k] for Y clipped to [0,1] includes endpoint atoms.
    return quad(lambda x: degree * x ** (degree - 1) * distribution.sf(x), 0, 1)[0]


def calibrate():
    result = {}
    for family in FAMILIES[1:]:
        param = brentq(lambda p: clipped_moment(law(family, p), 1) - MEAN, 0.1, 0.7)
        calibrated = law(family, param)
        mean = clipped_moment(calibrated, 1)
        result[family] = dict(parameter=param, original_mean=clipped_moment(law(family, MEAN), 1),
                              postclip_mean=mean, postclip_variance=clipped_moment(calibrated, 2) - mean**2)
    return result


def weight_draw(rng, family, param, shape):
    if family == 'Beta':
        values = rng.beta(7 * param, 7 * (1 - param), size=shape)
    elif family == 'Gamma':
        values = rng.gamma(2, param / 2, size=shape)
    elif family == 'Lognormal':
        values = rng.lognormal(np.log(param) - 0.6**2 / 2, 0.6, size=shape)
    else:
        values = rng.normal(param, 0.15, size=shape)
    return np.clip(values, 0, 1)


def simulate(parameters):
    model = SMHG(200, 2, 100, 5, seed=99)
    inc, sizes = build_incidence(model.hyperedges, model.n)
    inc = inc.tocsr()
    tr = inc.T.tocsr()
    n, m = inc.shape
    incident_nodes = np.flatnonzero(np.asarray(inc.sum(axis=1)).ravel())
    streams = np.random.SeedSequence(2212017).spawn(2 + len(FAMILIES) - 1)
    init, updates, *weight_streams = [np.random.default_rng(s) for s in streams]
    initial = np.zeros((n, 1, RUNS), dtype=bool)
    for rep in range(RUNS):
        initial[init.choice(incident_nodes, 8, replace=False), 0, rep] = True
    dimensions = (n, len(GRID), RUNS)
    states = {name: np.broadcast_to(initial, dimensions).copy() for name in FAMILIES}
    late = {name: np.zeros(dimensions[1:]) for name in FAMILIES}
    for t in range(1, STEPS + 1):
        recover = updates.random((n, 1, RUNS)) < 0.3
        target = updates.random((n, 1, RUNS))
        for index, name in enumerate(FAMILIES):
            old = states[name]
            quorum = (tr @ old.reshape(n, -1) >= np.ceil(0.25 * sizes)[:, None]).reshape(m, len(GRID), RUNS)
            weights = MEAN if name == 'Constant' else weight_draw(
                weight_streams[index - 1], name, parameters[name]['parameter'], (m, 1, RUNS))
            pressure = (inc @ (quorum * weights).reshape(m, -1)).reshape(dimensions)
            p = -np.expm1(np.log1p(-GRID)[None, :, None] * pressure)
            new = (old & ~recover) | (target < p)
            states[name] = new
            if t > STEPS - WINDOW:
                late[name] += new.mean(axis=0) / WINDOW
    return late


def summarize(late):
    bootstrap = np.random.default_rng(62542).integers(RUNS, size=(3000, RUNS))
    curves, draws, points = {}, {}, {}
    for name in FAMILIES:
        mean = late[name].mean(axis=1)
        samples = late[name][:, bootstrap].mean(axis=2)
        points[name] = crossing(GRID, mean)
        draws[name] = np.array([crossing(GRID, curve) for curve in samples.T], dtype=float)
        curves[name] = dict(mean=mean.tolist(), threshold=points[name], ci=np.nanquantile(draws[name], [.025, .975]).tolist(),
                            bracketed=int(np.isfinite(draws[name]).sum()))
    for name in FAMILIES[1:]:
        diff = draws[name] - draws['Constant']
        curves[name].update(diff=points[name] - points['Constant'], diff_ci=np.nanquantile(diff, [.025, .975]).tolist(),
                            diff_variance=float(np.nanvar(diff, ddof=1)),
                            diff_bracketed=int(np.isfinite(diff).sum()))
    return curves


if __name__ == '__main__':
    parameters = calibrate()
    archive = HERE / 'calibrated_families_runs.npz'
    if '--simulate' in sys.argv:
        outcomes = simulate(parameters)
        np.savez_compressed(archive, **outcomes)
    else:
        with np.load(archive) as runs:
            outcomes = {name: runs[name] for name in FAMILIES}
    result = dict(mean=MEAN, runs=RUNS, T=STEPS, late_window=WINDOW, grid=GRID.tolist(),
                  bootstrap=3000, weight_laws=parameters, outcomes=summarize(outcomes))
    (HERE / 'calibrated_families.json').write_text(json.dumps(result, indent=2) + '\n')
    for name, row in result['outcomes'].items():
        print(name, row['threshold'], row['ci'], row.get('diff_ci'), row['bracketed'])
