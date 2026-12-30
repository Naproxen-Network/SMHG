"""Confirm the finite-time crossing with each layer's full weight multiset fixed.

Frozen uses a random initial assignment. IID uses a fresh uniform permutation.
Finite memory swaps randomly paired positions with probability
(1-r)(m-1)/m. A centered tagged weight has one-step correlation r because
its random partner has conditional mean -x/(m-1). Both the empirical mean
and variance in every layer are identical at every update for random arms.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from numba import njit
from scipy.special import betaincinv
from check_memory import HERE, crossings, sim

RUNS, SEED, BOOT_SEED = 512, 94562817, 419056
GAMMA_TAU = 3.
NAMES = ['constant','iid_permutation','memory_3','frozen']
ARCHIVE = HERE/'exact_budget_runs.npz'


@njit(nogil=True)
def swap_path(initial, matchings, coins, p):
    steps, m = matchings.shape
    out = np.empty((steps,m))
    out[0] = initial
    for t in range(1, steps):
        out[t] = out[t-1]
        for j in range(m//2):
            if coins[t,j] < p:
                a,b = matchings[t,2*j], matchings[t,2*j+1]
                out[t,a],out[t,b] = out[t,b],out[t,a]
    return out


def simulate():
    network = sim.SMHG(200,2,100,avg_size=5,seed=sim.TOPOLOGY_SEED)
    incidence,sizes = sim.build_incidence(network.hyperedges,network.n)
    args = (incidence.indptr, incidence.indices, np.ceil(sim.THETA*sizes).astype(np.int64))
    pool = np.unique(incidence.indices)
    m = len(network.hyperedges[0]); assert m==100 and len(sizes)==2*m
    deck = betaincinv(sim.MU*1.4,(1-sim.MU)*1.4,(np.arange(m)+.5)/m)
    deck += sim.MU-deck.mean()
    assert deck.min()>=0 and deck.max()<=1
    inv = 1/(-np.log1p(-sim.BETA))
    def replicate(seed):
        event_seed, weight_seed = seed.spawn(2)
        rng, weights = np.random.default_rng(event_seed),np.random.default_rng(weight_seed)
        initial = np.isin(np.arange(network.n),rng.choice(pool,sim.INITIAL,replace=False))
        recover = rng.random((sim.STEPS,network.n)) < sim.GAMMA
        expo = rng.exponential(size=recover.shape)
        paths = np.empty((4,sim.STEPS,len(sizes)))
        paths[0]=sim.MU
        for layer in range(2):
            slot=slice(layer*m,(layer+1)*m)
            permutations=weights.random((sim.STEPS,m)).argsort(axis=1)
            shuffled=deck[permutations]
            paths[1,:,slot]=shuffled
            matchings=weights.random((sim.STEPS,m)).argsort(axis=1)
            coins=weights.random((sim.STEPS,m//2))
            p=(1-np.exp(-sim.GAMMA/GAMMA_TAU))*(m-1)/m
            paths[2,:,slot]=swap_path(shuffled[0],matchings,coins,p)
            paths[3,:,slot]=shuffled[0]
            assert np.allclose(paths[:,:,slot].mean(axis=2),sim.MU)
            assert np.allclose(paths[1:,:,slot].var(axis=2),deck.var())
        out=np.empty((len(NAMES),len(inv)))
        for a,path in enumerate(paths):
            for g,iv in enumerate(inv):
                out[a,g]=sim.trajectory(*args,iv,path,initial,recover,expo,initial,False,sizes)[0]
        return out
    seeds=np.random.SeedSequence(SEED).spawn(RUNS)
    rows=[replicate(seeds[0])]
    with ThreadPoolExecutor(max_workers=2) as executor:
        rows.extend(executor.map(replicate,seeds[1:]))
    np.savez_compressed(ARCHIVE,phase=np.array(rows),beta=sim.BETA,deck=deck)


def analyze():
    raw=np.load(ARCHIVE); obs=raw['phase']; beta=raw['beta']
    rng=np.random.default_rng(BOOT_SEED)
    weights=rng.multinomial(RUNS,np.full(RUNS,1/RUNS),size=4000)
    boot=np.einsum('br,rsg->bsg',weights,obs,optimize=False)/RUNS
    with (HERE/'exact_budget.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['cutoff','arm','reference','beta_arm','delta','lo_pointwise','hi_pointwise'])
        for cutoff in (.01,.02,.04):
            points=crossings(obs.mean(axis=0),beta,cutoff);draws=crossings(boot,beta,cutoff)
            for a,b in [(1,0),(2,0),(3,0),(2,1),(3,1)]:
                w.writerow([cutoff,NAMES[a],NAMES[b],points[a],points[a]-points[b],*np.quantile(draws[:,a]-draws[:,b],[.025,.975])])
    print('Empirical layer variance:',raw['deck'].var())

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--simulate',action='store_true')
    if parser.parse_args().simulate:simulate()
    analyze()
