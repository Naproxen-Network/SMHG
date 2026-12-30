"""Topology-aware one-active-node approximation on the fixed Figure 7 topology.

Match the long-run log growth of a product of one-source response matrices to
its deterministic value at the measured constant-weight threshold. This does
not simulate nonlinear trajectories or fit the random-strength regimes.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from numba import njit

from phase import GAMMA, MU, KAPPAS, SETTINGS, THETA, TOPOLOGY_SEED, weight_path
from core.smhg_model import SMHG

OUT = Path(__file__).resolve().parent
PATHS, BURN, MEASURE = 64, 100, 220
SEED = 670294


def eligible_pairs(layers):
    edges = [e for layer in layers.values() for e in layer if THETA*len(e)<=1]
    index = {}
    edge_list, pair_list = [],[]
    for h,edge in enumerate(edges):
        for i in edge:
            for j in edge:
                pair_index = index.setdefault((i,j),len(index))
                edge_list.append(h)
                pair_list.append(pair_index)
    ij = np.array(list(index)).T.copy()
    return ij[0],ij[1],np.array(edge_list),np.array(pair_list),len(edges)


@njit(nogil=True)
def log_growth(weight,log_escape,n,rows,cols,edges,pairs,burn):
    v = np.full((len(log_escape),n),1./n)
    log_gain = np.zeros(len(log_escape))
    pressure = np.empty(len(rows))
    updates = np.empty(n)
    for t in range(len(weight)):
        pressure[:] = 0.
        for j in range(len(edges)):
            pressure[pairs[j]] += weight[t,edges[j]]
        for b,h in enumerate(log_escape):
            updates[:] = (1-GAMMA)*v[b]
            for k in range(len(rows)):
                i,j = rows[k],cols[k]
                gain = -np.expm1(h * pressure[k])
                if i==j:
                    gain *= GAMMA
                updates[i] += gain*v[b,j]
            norm = np.sum(updates)
            v[b,:] = updates/norm
            if t>=burn:
                log_gain[b] += np.log(norm)
    return log_gain/(len(weight)-burn)


def main(dense=False):
    settings, concentrations = SETTINGS, KAPPAS
    stem = 'linear_response'
    if dense:
        from dense_phase import CONDITIONS, DRAW_ORDER
        settings, concentrations = CONDITIONS, DRAW_ORDER
        stem += '_dense'
    phase = json.loads((OUT/'phase_results.json').read_text())['phase']
    anchor = phase[0]['theta']
    beta = np.array([.045,.065,.085,.10,.115,.125,anchor,.145,.165,.19,.22])
    substrate = SMHG(200,2,100,avg_size=5,seed=TOPOLOGY_SEED)
    rows,cols,edges,pairs,m = eligible_pairs(substrate.hyperedges)
    shape=(BURN+MEASURE,m)
    h = np.log1p(-beta)
    deterministic = log_growth(np.full(shape,MU),h,substrate.n,rows,cols,edges,pairs,BURN)
    target = deterministic[6]
    def run(seed):
        rng = np.random.default_rng(seed)
        renew=rng.random(shape)
        candidates={k: rng.beta(MU*k,(1-MU)*k,size=shape) for k in concentrations}
        rates=[deterministic]
        for k,r in settings[1:]:
            w=weight_path(candidates[k],renew,r)
            rates.append(log_growth(w,h,substrate.n,rows,cols,edges,pairs,BURN))
        return rates
    if '--simulate' in sys.argv:
        seeds=np.random.SeedSequence(SEED).spawn(PATHS)
        stats=[run(seeds[0])]
        with ThreadPoolExecutor(max_workers=6 if dense else 2) as workers:
            for i,arr in enumerate(workers.map(run,seeds[1:]),start=2):
                stats.append(arr)
                if i%16==0:
                    print(f'{i}/{PATHS} weight paths',flush=True)
        stats=np.asarray(stats)
        np.savez_compressed(OUT/(stem+'_runs.npz'),log_growth=stats,beta=beta)
    else:
        with np.load(OUT/(stem+'_runs.npz')) as archive:
            np.testing.assert_allclose(archive['beta'], beta, rtol=0, atol=1e-14)
            stats = archive['log_growth']
        assert stats.shape == (PATHS, len(settings), len(beta))
    result=dict(paths=PATHS,burn=BURN,measure=MEASURE,seed=SEED,eligible_groups=m,
                target_log_growth=target,beta=beta.tolist(),phase=[])
    for (k,r), curve in zip(settings,stats.mean(axis=0)):
        if not curve[0]<target<curve[-1]:
            raise ValueError('Growth anchor outside sampled range')
        result['phase'].append(dict(kappa=k,retention=r,curve=curve.tolist(),
                             prediction=float(np.interp(target,curve,beta))))
    (OUT/(stem+'.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main(dense="--dense" in sys.argv[1:])
