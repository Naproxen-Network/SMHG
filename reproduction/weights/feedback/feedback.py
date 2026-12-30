"""Paired mechanistic replays on Fig. 7(c). No changes to input archives.

Use python3 -B feedback.py to regenerate the new, trajectory-based diagnostics.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
from numba import njit
from scipy.special import hyp1f1

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.insert(0,str(CODE))
from core.smhg_model import SMHG

REV = HERE.parent
COHORTS = [(654192,REV/'dense_phase_runs.npz'),
           (67231859,REV/'checks/grid_repeat_runs.npz')]
MU = 2/7
N, M, T = 200, 200, 150
GAMMA, THETA = .3, .25
K = (35.,14.,7.,4.,3.,2.,1.4)
ORDER = (35.,7.,1.4,14.,4.,3.,2.)
TIMES = np.array([0.,1/6,1/3,2/3,1.,2.,3.,6.,np.inf])
R = np.r_[0.,np.exp(-GAMMA/TIMES[1:])]
V = MU*(1-MU)/(1+np.array(K))
FOCUS = np.array([.135,.115,.16])
BETA = np.array([.08,.10,.115,.125,.135,.145,.15,.155,.16,.165,.175,.19,.21,.24,.28])
INDEX = [np.flatnonzero(BETA==b)[0] for b in FOCUS]
INVS = 1./(-np.log1p(-FOCUS))
# Confluent hypergeometric expression for the Laplace transform of each Beta law
L = hyp1f1(MU*np.array(K)[:,None],np.array(K)[:,None],np.log1p(-FOCUS)[None,:])
LABELS = ['eligible_edges','current_centered_sum','history_centered_sum','eligible_targets',
          'iid_expected','history_expected','realized_weight_expected','excess_new_only',
          'excess_reactivation','active_before','eligible_runs','prev_centered_sum',
          'sum_excess_per_exposure','exposure_steps','same_layer_centered_sum']
F = len(LABELS)
WINDOWS = [(0,1),(1,30),(30,120),(120,150)]
HIGHLIGHTS = [0,6,8]

def topology():
    network=SMHG(N,2,100,avg_size=5,seed=99)
    edges=[e for a in sorted(network.hyperedges) for e in network.hyperedges[a]]
    sizes=np.array(list(map(len,edges)),dtype=np.int32)
    ptr=np.r_[0,np.cumsum(sizes,dtype=np.int32)].astype(np.int32)
    members=np.array([i for e in edges for i in e],dtype=np.int32)
    connected=np.unique(members)
    needs=np.ceil(THETA*sizes).astype(np.int32)
    assert len(connected)==N and sum(needs==1)==94
    return (ptr,members,needs),connected

@njit(nogil=True)
def path(candidates, renewal, r):
    w=candidates.copy()
    for t in range(1,T):
        for e in range(M):
            if renewal[t,e]<r: w[t,e]=w[t-1,e]
    return w

@njit(nogil=True)
def replay(ptr, members, needs, init, recover, trials, w, r, inv, laplace):
    """Thresholds from state before recovery. Trial and recovery draws match phase.py."""
    a=init.copy()
    pressure=np.zeros(N)
    qref=np.empty(N)
    qmem=np.empty(N)
    layer_mean=np.empty(2)
    late=0.
    d=np.zeros((T,F))
    for t in range(T):
        if not a.any(): break
        pressure[:]=0.
        qref[:]=1.
        qmem[:]=1.
        for layer in range(2):
            layer_mean[layer]=w[t,layer*100:(layer+1)*100].sum()/100.
        for e in range(M):
            count=0
            for p in range(ptr[e],ptr[e+1]): count+=a[members[p]]
            if count<needs[e]: continue
            x=w[t,e]
            # First update is stationary, prior to any history-dependent selection.
            prev=w[t-1,e] if t>0 else MU
            q=laplace + r*(np.exp(-prev/inv)-laplace) if t>0 else laplace
            d[t,0]+=1.
            d[t,1]+=x-MU
            d[t,2]+=r*(prev-MU)
            d[t,11]+=prev-MU
            d[t,14]+=x-layer_mean[e//100]
            for p in range(ptr[e],ptr[e+1]):
                i=members[p]
                pressure[i]+=x
                qref[i]*=laplace
                qmem[i]*=q
        d[t,9]=a.sum()
        d[t,10]=1. if d[t,0]>0 else 0.
        for i in range(N):
            if qref[i]<1.:
                # Account for immediate reactivation of nodes recovering this update.
                h=GAMMA if a[i] else 1.
                d[t,3]+=h
                d[t,4]+=h*(1.-qref[i])
                d[t,5]+=h*(1.-qmem[i])
                d[t,6]+=h*(1.-np.exp(-pressure[i]/inv))
                d[t,7+int(a[i])]+=h*(qref[i]-qmem[i])
            a[i]=(a[i] and not recover[t,i]) or trials[t,i]*inv<pressure[i]
        if d[t,3]>0.:
            d[t,12]=(d[t,5]-d[t,4])/d[t,3]
            d[t,13]=1.
        if t>=120: late+=a.sum()/(30*N)
    return late,d

def replicate(seed):
    # Original phase.py stream layout and dense_phase.py candidate order.
    events,saved,renewal_rng,_,init_rng=[np.random.default_rng(s) for s in seed.spawn(5)]
    groups,connected=STRUCTURE
    init=np.isin(np.arange(N),init_rng.choice(connected,8,replace=False))
    rec=events.random((T,N))<GAMMA
    trials=events.exponential(size=(T,N))
    renewal=renewal_rng.random((T,M))
    values=np.empty((len(K),len(R),len(FOCUS)))
    sums=np.empty(values.shape+(len(WINDOWS),F))
    selected=np.empty((len(HIGHLIGHTS),T,F))
    for k in ORDER:
        candidates=saved.beta(MU*k,(1-MU)*k,size=(T,M))
        i=K.index(k)
        for j,r in enumerate(R):
            w=path(candidates,renewal,r)
            for b,inv in enumerate(INVS):
                values[i,j,b],d=replay(*groups,init,rec,trials,w,r,inv,L[i,b])
                if k==1.4 and j in HIGHLIGHTS and b==0:
                    selected[HIGHLIGHTS.index(j)]=d
                sums[i,j,b]=np.add.reduceat(d,[a for a,_ in WINDOWS],axis=0)
    return values,sums,selected

STRUCTURE=topology()

def run():
    start=time.time()
    predictions=[]
    stats=[]
    trace=[]
    archives=[]
    seeds=[]
    for master,archive in COHORTS:
        seeds.extend(np.random.SeedSequence(master).spawn(256))
        with np.load(archive) as src:
            np.testing.assert_array_equal(BETA,src['beta'])
            archives.append(src['phase'][:,1:,:].reshape(256,len(K),len(R),-1))
    reference=np.concatenate(archives,axis=0)[...,INDEX]
    with ThreadPoolExecutor(max_workers=3) as executor:
        first=replicate(seeds[0])
        np.testing.assert_array_equal(first[0],reference[0])
        print('First 189 outcomes identical to stored runs.',flush=True)
        for idx,(obs,sums,selected) in enumerate(executor.map(replicate,seeds[1:]),start=1):
            np.testing.assert_array_equal(obs,reference[idx])
            if idx==1:
                predictions.append(first[0]); stats.append(first[1]); trace.append(first[2])
            predictions.append(obs); stats.append(sums); trace.append(selected)
            if (idx+1)%64==0:
                print(idx+1,'runs',time.time()-start, 'seconds',flush=True)
    np.savez_compressed(HERE/'events.npz',results=np.array(predictions),statistics=np.array(stats),
                        trace=np.array(trace),labels=LABELS,window=WINDOWS,
                        beta=FOCUS,variance=V,retention=R,selected=HIGHLIGHTS)
    print('Archived outcomes verified:',reference.size,'elapsed',time.time()-start,flush=True)

if __name__=='__main__':
    run()
