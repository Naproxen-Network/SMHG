"""Fixed-mean Beta variance × memory experiment on the original Fig. 7 topology.

The declared endpoints, simulation grid, and seeds below are fixed across runs.
Use --simulate to regenerate the run-level archive, or run without arguments
to calculate intervals and the exposure-window benchmark from the archive.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import scipy
from numba import njit
from scipy.optimize import brentq
from scipy.special import roots_jacobi

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from core.exp_dynamics import build_incidence
from core.smhg_model import SMHG

MU = 2 / 7
GAMMA = .3
THETA = .25
RUNS = 256
STEPS = 150
TAIL = 30
INITIAL = 8
BETA = np.array([.08,.10,.115,.125,.135,.145,.15,.155,.16,.165,.175,.19,.21,.24,.28])
FOCUS = .16
KAPPAS = np.array([35.,7.,1.4])
RHO = np.array([0., np.exp(-3*GAMMA), np.exp(-GAMMA), np.exp(-GAMMA/3), 1.])
SETTINGS = [(None, 0.)] + [(float(k),float(r)) for k in KAPPAS for r in RHO]
SECONDARY = [(None,0.),(7.,0.),(7.,float(RHO[2])),(7.,float(RHO[3])),(7.,1.)]
METRICS = ['arrival','restricted_first_step','outbreak','extinction','coactivation']
TOPOLOGY_SEED = 99
DYNAMICS_SEED = 654192
BOOTSTRAP_SEED = 89375
BOOTSTRAPS = 3000


@njit(nogil=True)
def weight_path(fresh, renewal, retention):
    w = fresh.copy()
    for t in range(1, w.shape[0]):
        for e in range(w.shape[1]):
            if renewal[t,e] < retention:
                w[t,e] = w[t-1,e]
    return w


@njit(nogil=True)
def trajectory(edge_ptr, members, required, inv_rate, weight, initial, recovers,
               exponential, target, diagnostics, group_size):
    """Use the original weighted-exponent transition and pre-recovery activation."""
    steps, n = recovers.shape
    pressure = np.zeros(n)
    active_groups = np.zeros(len(required), dtype=np.bool_)
    late = 0.
    first = steps+1
    outbreak = False
    joint = False
    state = initial.copy()
    alive = state.sum()
    for t in range(steps):
        if alive == 0:
            break
        pressure[:] = 0.
        for e in range(len(required)):
            count = 0
            for p in range(edge_ptr[e], edge_ptr[e+1]):
                count += state[members[p]]
            active_groups[e] = count >= required[e]
            if active_groups[e]:
                for p in range(edge_ptr[e], edge_ptr[e+1]):
                    pressure[members[p]] += weight[t,e]
        new = (state & ~recovers[t]) | (exponential[t]*inv_rate < pressure)
        alive = new.sum()
        if t >= steps-TAIL:
            late += alive / (TAIL*n)
        if diagnostics:
            if first == steps+1 and np.any(new & target):
                first = t+1
            if alive >= np.ceil(.10*n):
                outbreak = True
            if not joint and t < 10:
                for e in range(len(required)):
                    if active_groups[e] and group_size[e] >= 3:
                        gain = 0
                        for p in range(edge_ptr[e],edge_ptr[e+1]):
                            node = members[p]
                            gain += new[node] and not state[node]
                        if gain >= 2:
                            joint = True
                            break
        state = new
    return late, first<=steps, first, outbreak, alive==0, joint


def simulate(output=None, run_count=RUNS, master_seed=DYNAMICS_SEED, settings=SETTINGS,
             secondary=SECONDARY, kappa_order=KAPPAS, workers=2):
    network = SMHG(200,2,100,avg_size=5,seed=TOPOLOGY_SEED)
    incidence,sizes = build_incidence(network.hyperedges, network.n)
    groups = (incidence.indptr, incidence.indices, np.ceil(THETA*sizes).astype(np.int64))
    layers = [set().union(*edges) for edges in network.hyperedges.values()]
    source = np.array(sorted(layers[0]-layers[1]))
    target = np.isin(np.arange(network.n), list(layers[1]-layers[0]))
    connected = np.array(sorted(layers[0] | layers[1]))
    inv_rate = 1./(-np.log1p(-BETA))
    seed_rows = np.random.SeedSequence(master_seed).spawn(run_count)
    def replicate(seed):
        events, saved, renewal_rng, secondary_rng, init_rng = [
            np.random.default_rng(s) for s in seed.spawn(5)]
        # Independent trajectories across replicate indices. All conditions
        # within a replicate share node uniforms and the initial node set.
        phase_seed = np.isin(np.arange(network.n), init_rng.choice(connected, INITIAL, replace=False))
        layer_seed = np.isin(np.arange(network.n), init_rng.choice(source, INITIAL, replace=False))
        shape = (STEPS, network.n)
        recover = events.random(shape) < GAMMA
        trials = events.exponential(size=shape)
        recover2 = secondary_rng.random(shape) < GAMMA
        trials2 = secondary_rng.exponential(size=shape)
        edge_shape = (STEPS, len(sizes))
        renewal = renewal_rng.random(edge_shape)
        candidates = {k: saved.beta(MU*k,(1-MU)*k,size=edge_shape)
                      for k in kappa_order if any(k == setting[0] for setting in settings)}
        obs = np.zeros((len(settings),len(BETA)))
        extra = np.zeros((len(secondary), len(METRICS)))
        for i, (k,r) in enumerate(settings):
            path = np.full(edge_shape,MU) if k is None else weight_path(candidates[k],renewal,r)
            for j,inv in enumerate(inv_rate):
                obs[i,j] = trajectory(*groups, inv, path, phase_seed, recover, trials, target, False, sizes)[0]
            if (k,r) in secondary:
                extra[secondary.index((k,r))] = trajectory(
                    *groups, 1./(-np.log1p(-FOCUS)), path, layer_seed, recover2, trials2,
                    target, True, sizes)[1:]
        return obs, extra
    first = replicate(seed_rows[0])
    phase, endpoints = [first[0]], [first[1]]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index,(obs,extra) in enumerate(executor.map(replicate,seed_rows[1:]), start=2):
            phase.append(obs)
            endpoints.append(extra)
            if index % 32 == 0:
                print(f'{index}/{run_count} replicates completed', flush=True)
    np.savez_compressed(output or OUT/'phase_runs.npz', phase=np.array(phase),
                        endpoints=np.array(endpoints), beta=BETA, source=source, target=np.flatnonzero(target))


def crossings(curves):
    above = curves >= .02
    first = np.argmax(above,axis=-1)
    right = np.take_along_axis(curves,first[...,None],axis=-1)[...,0]
    left = np.take_along_axis(curves,(first-1)[...,None],axis=-1)[...,0]
    valid = above.any(axis=-1) & (first>0)
    result = np.full(valid.shape, np.nan)
    result[valid] = (BETA[first[valid]-1] + (.02-left[valid])/(right[valid]-left[valid]) *
                     (BETA[first[valid]]-BETA[first[valid]-1]))
    return result


def window_benchmark(k,r,beta_anchor):
    """Single-group lifetime D~Geom(gamma); exact for the prescribed window."""
    if k is None:
        return beta_anchor
    abscissa,weights = roots_jacobi(64,(1-MU)*k-1,MU*k-1)
    x = (1+abscissa)/2
    weights = weights / weights.sum()
    def echo(beta):
        q = np.exp(np.log1p(-beta)*x)
        a = np.sum(weights*q / (1.-(1.-GAMMA)*r*q))
        return GAMMA*a / (1.-(1.-GAMMA)*(1.-r)*a)
    q_anchor = np.exp(np.log1p(-beta_anchor)*MU)
    target = GAMMA*q_anchor/(1.-(1.-GAMMA)*q_anchor)
    return brentq(lambda b: echo(b)-target,.001,.95)


def interval(x):
    return np.nanquantile(x,[.025,.975],axis=0).T.tolist()


def summarize():
    data = np.load(OUT/'phase_runs.npz')
    phase, endpoints = data['phase'], data['endpoints']
    boots = np.random.default_rng(BOOTSTRAP_SEED).multinomial(RUNS,np.full(RUNS,1/RUNS),size=BOOTSTRAPS)
    # One set of replicate weights couples all rates, memory settings and outcomes.
    fit = crossings(phase.mean(axis=0))
    boot_fit = crossings(np.einsum("br,rsg->bsg", boots, phase, optimize=False) / RUNS)
    delta = fit-fit[0]
    boot_delta = boot_fit-boot_fit[:,[0]]
    joint_half = np.quantile(np.nanmax(np.abs(boot_delta[:,1:]-delta[None,1:]),axis=1),.95)
    means = endpoints.mean(axis=0)
    boot_out = np.einsum("br,rsm->bsm", boots, endpoints, optimize=False) / RUNS
    # Separate family of 4 treatment contrasts per endpoint using a max-deviation band.
    dd = means-means[[0]]
    bd = boot_out-boot_out[:,[0]]
    endpoint_margin = np.quantile(np.max(np.abs(bd[:,1:]-dd[None,1:]),axis=1),.95,axis=0)
    # Jointly compare all 20 secondary contrasts despite their different units.
    scale = bd[:,1:].std(axis=0,ddof=1)
    max_t = np.max(np.abs(bd[:,1:]-dd[None,1:])/scale, axis=(1,2))
    all_endpoints_margin = np.vstack([np.zeros(len(METRICS)), scale*np.quantile(max_t,.95)])
    report = dict(protocol=dict(weight_mean=MU,gamma=GAMMA,theta=THETA,initial=INITIAL,
                  runs=RUNS,steps=STEPS,late_window=TAIL,grid=BETA.tolist(),focus_beta=FOCUS,
                  topology_seed=TOPOLOGY_SEED,seed=DYNAMICS_SEED,bootstrap_seed=BOOTSTRAP_SEED,
                  source_pool=len(data['source']),target_pool=len(data['target']),
                  bootstrap_B=BOOTSTRAPS,numpy=np.__version__,scipy=scipy.__version__),
                  phase=[],endpoints=[],metrics=METRICS,simultaneous_threshold_halfwidth=joint_half)
    for i,(k,r) in enumerate(SETTINGS):
        report['phase'].append(dict(kappa=k,retention=r,
            variance=0 if k is None else MU*(1-MU)/(k+1),theta=fit[i],theta_ci=interval(boot_fit[:,i]),
            delta=delta[i],delta_ci=interval(boot_delta[:,i]),
            bracketed=int(np.isfinite(boot_delta[:,i]).sum()),
            prediction=window_benchmark(k,r,fit[0]),curve=phase[:,i].mean(axis=0).tolist()))
    for i,(k,r) in enumerate(SECONDARY):
        report['endpoints'].append(dict(kappa=k,retention=r,values=means[i].tolist(),
                    ci=interval(boot_out[:,i]),delta=dd[i].tolist(),delta_ci=interval(bd[:,i]),
                    joint_halfwidth=endpoint_margin.tolist(),all_endpoints_halfwidth=all_endpoints_margin[i].tolist()))
    out = OUT/'phase_results.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(out,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate', action='store_true')
    if parser.parse_args().simulate:
        simulate()
    summarize()
