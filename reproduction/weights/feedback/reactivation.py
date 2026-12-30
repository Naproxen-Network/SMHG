"""Exploratory sensitivity: prevent immediate reactivation, keeping pre-update group eligibility."""
import argparse
import numpy as np
import pandas as pd
from numba import njit
from concurrent.futures import ThreadPoolExecutor
from feedback import HERE,STRUCTURE,MU,N,T,M,THETA,GAMMA,R,HIGHLIGHTS,ORDER,path,BETA
from new_runs import MASTER,NPAIRS,INVGRID,late_only
from summarize import cross,resample,BOOT,SEED

@njit(nogil=True)
def no_reactivation(ptr,members,needs,init,recover,trials,w,inv):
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
            if a[i]: a[i]=not recover[t,i]
            else: a[i]=trials[t,i]*inv<pressure[i]
        if t>=120: late+=a.sum()/(30*N)
    return late

def pair(seed):
    events,saved,renewal_rng,_,init_rng=[np.random.default_rng(s) for s in seed.spawn(5)]
    groups,connected=STRUCTURE
    init=np.isin(np.arange(N),init_rng.choice(connected,8,replace=False))
    rec=events.random((T,N))<GAMMA
    trials=events.exponential(size=(T,N))
    renewal=renewal_rng.random((T,M))
    values=np.empty((2,len(HIGHLIGHTS),len(BETA)))
    for k in ORDER:
        candidates=saved.beta(MU*k,(1-MU)*k,size=(T,M))
        if k==1.4: break
    for j,index in enumerate(HIGHLIGHTS):
        w=path(candidates,renewal,R[index])
        for g,inv in enumerate(INVGRID):
            values[0,j,g]=late_only(*groups,init,rec,trials,w,inv)
            values[1,j,g]=no_reactivation(*groups,init,rec,trials,w,inv)
    return values

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--analyze-only', action='store_true')
    if parser.parse_args().analyze_only:
        with np.load(HERE/'reactivation.npz') as archive:
            np.testing.assert_array_equal(archive['grid'],BETA)
            curves=archive['phase']
    else:
        seeds=np.random.SeedSequence(MASTER).spawn(NPAIRS)
        first=pair(seeds[0])
        with ThreadPoolExecutor(max_workers=3) as ex:
            curves=np.array([first,*ex.map(pair,seeds[1:])])
        np.savez_compressed(HERE/'reactivation.npz',phase=curves,grid=BETA)
    np.testing.assert_array_equal(curves[:,0],np.load(HERE/'new_runs.npz')['phase'][:,-1,HIGHLIGHTS,:])
    w=np.vstack([np.ones(NPAIRS),np.random.default_rng(SEED).multinomial(
        NPAIRS,np.ones(NPAIRS)/NPAIRS,size=BOOT)])/NPAIRS
    onset=cross(resample(w,curves))
    shift=onset-onset[:,:,[0]]
    did=shift[:,1]-shift[:,0]
    rows=[]
    for i,name in enumerate(['original','no_immediate']):
        for j,condition in enumerate(['iid','memory_3','frozen']):
            row={'rule':name,'condition':condition}
            fields={'onset':onset[:,i,j],'shift_vs_iid':shift[:,i,j]}
            if i==1: fields['change_in_shift']=did[:,j]
            for key,val in fields.items():
                row[key]=val[0]
                row[key+'_lo'],row[key+'_hi']=np.quantile(val[1:],[.025,.975])
            rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'reactivation.csv',index=False,float_format='%.10g')
    print(out.to_string(index=False))

if __name__=='__main__':
    main()
