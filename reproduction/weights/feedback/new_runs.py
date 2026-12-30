"""Independent 1024-pair, 63-cell confirmation, all 15 original rates."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from numba import njit
from feedback import (T,M,N,GAMMA,MU,K,ORDER,R,FOCUS,BETA,INDEX,HERE,STRUCTURE,
                      path,replay,L,INVS,WINDOWS,F,HIGHLIGHTS,LABELS,V)

NPAIRS=1024
MASTER=12260497
INVGRID=1./(-np.log1p(-BETA))

@njit(nogil=True)
def late_only(ptr,members,needs,init,recover,trials,w,inv):
    a=init.copy()
    pressure=np.zeros(N)
    late=0.
    for t in range(T):
        if not a.any(): break
        pressure[:]=0.
        for e in range(M):
            count=0
            for p in range(ptr[e],ptr[e+1]): count+=a[members[p]]
            if count>=needs[e]:
                for p in range(ptr[e],ptr[e+1]): pressure[members[p]]+=w[t,e]
        for i in range(N):
            a[i]=(a[i] and not recover[t,i]) or trials[t,i]*inv<pressure[i]
        if t>=120: late+=a.sum()/(30*N)
    return late

def fresh_replicate(seed):
    events,saved,renewal_rng,_,init_rng=[np.random.default_rng(s) for s in seed.spawn(5)]
    groups,connected=STRUCTURE
    init=np.isin(np.arange(N),init_rng.choice(connected,8,replace=False))
    rec=events.random((T,N))<GAMMA
    trials=events.exponential(size=(T,N))
    renewal=renewal_rng.random((T,M))
    values=np.empty((len(K),len(R),len(BETA)))
    sums=np.empty((len(K),len(R),len(FOCUS),len(WINDOWS),F))
    selected=np.empty((len(HIGHLIGHTS),T,F))
    for k in ORDER:
        candidates=saved.beta(MU*k,(1-MU)*k,size=(T,M))
        i=K.index(k)
        for j,r in enumerate(R):
            w=path(candidates,renewal,r)
            for g,inv in enumerate(INVGRID):
                values[i,j,g]=late_only(*groups,init,rec,trials,w,inv)
            for b,inv in enumerate(INVS):
                late,d=replay(*groups,init,rec,trials,w,r,inv,L[i,b])
                assert values[i,j,INDEX[b]]==late
                if k==1.4 and j in HIGHLIGHTS and b==0:
                    selected[HIGHLIGHTS.index(j)]=d
                sums[i,j,b]=np.add.reduceat(d,[a for a,_ in WINDOWS],axis=0)
    return values,sums,selected

def run():
    start=time.time()
    seeds=np.random.SeedSequence(MASTER).spawn(NPAIRS)
    first=fresh_replicate(seeds[0])
    obs,sums,trace=[[entry] for entry in first]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for idx,(values,d,sel) in enumerate(ex.map(fresh_replicate,seeds[1:]),start=2):
            obs.append(values); sums.append(d); trace.append(sel)
            if idx%64==0: print(idx,round(time.time()-start,1),flush=True)
    np.savez_compressed(HERE/'new_runs.npz',phase=np.array(obs),statistics=np.array(sums),
                        trace=np.array(trace),labels=LABELS,window=WINDOWS,
                        beta=FOCUS,grid=BETA,variance=V,retention=R,selected=HIGHLIGHTS,seed=MASTER)
    print('Finished',time.time()-start,flush=True)

if __name__=='__main__':
    run()
