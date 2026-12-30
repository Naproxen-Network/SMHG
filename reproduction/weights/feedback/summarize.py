"""Mechanism and onset estimates with whole-pair percentile bootstrap."""
import numpy as np
import pandas as pd
from feedback import (HERE,K,V,R,TIMES,FOCUS,BETA,INDEX,COHORTS,HIGHLIGHTS,
                      F,LABELS,MU,L)
from scipy.special import roots_jacobi

BOOT=5000
SEED=1961417
WIN={'all':(slice(None),150),'first':(0,1),'early':(1,29),'middle':(2,90),'late':(3,30)}
CI=[.025,.975]

def load():
    with np.load(HERE/'new_runs.npz') as d:
        phase,stats,trace=d['phase'],d['statistics'],d['trace']
    with np.load(HERE/'events.npz') as d:
        original,original_trace=d['statistics'],d['trace']
        old=np.concatenate([np.load(f)['phase'][:,1:,:].reshape(256,len(K),len(R),-1)
                            for _,f in COHORTS])
        np.testing.assert_array_equal(old[...,INDEX],d['results'])
    for x,t in [(stats,trace),(original,original_trace)]:
        np.testing.assert_allclose(x[:,-1,HIGHLIGHTS,0].sum(-2),t.sum(-2),rtol=0,atol=1e-8)
        np.testing.assert_allclose(x[...,5]-x[...,4],x[...,7]+x[...,8],rtol=0,atol=1e-8)
        np.testing.assert_allclose(x[...,2],x[...,11]*R[None,None,:,None,None],rtol=0,atol=1e-8)
        assert np.all(x[:,:,0,:,:,4]==x[:,:,0,:,:,5])
        assert np.all(x[:,:,:,:,0,4]==x[:,:,:,:,0,5])
    for i,k in enumerate(K):
        xp,wp=roots_jacobi(32,(1-MU)*k-1,MU*k-1)
        quad=(wp/wp.sum()) @ np.power(1.-FOCUS,(xp[:,None]+1.)/2)
        np.testing.assert_allclose(quad,L[i],rtol=0,atol=1e-12)
    return {'new':(phase,stats,trace),'original':(old,original,original_trace)}

def cross(mean,level=.02):
    first=(mean>=level).argmax(axis=-1)
    assert (first>0).all()
    left=np.take_along_axis(mean,(first-1)[...,None],axis=-1)[...,0]
    right=np.take_along_axis(mean,first[...,None],axis=-1)[...,0]
    return BETA[first-1]+(level-left)/(right-left)*(BETA[first]-BETA[first-1])

def describe(d,nsteps):
    # Entries are mean over full replicates, summed over a time window.
    n=d[...,0]; exp=d[...,3]; diff=d[...,5]-d[...,4]
    return dict(B=d[...,1]/n,B_history=d[...,2]/n,B_within_layer=d[...,14]/n,
                edge_events_per_step=n/nsteps,exposed_targets_per_step=exp/nsteps,
                mean_active_before=d[...,9]/nsteps,
                steps_with_eligible_fraction=d[...,10]/nsteps,
                iid_per_step=d[...,4]/nsteps,history_per_step=d[...,5]/nsteps,
                excess_per_step=diff/nsteps,
                excess_new_per_step=d[...,7]/nsteps,
                excess_reactivated_per_step=d[...,8]/nsteps,
                excess_prevalence_pp=100*diff/(nsteps*200),
                excess_exposure_pp=100*diff/exp,
                excess_exposure_pp_realized=100*(d[...,6]-d[...,4])/exp,
                relative_gain_pct=100*diff/d[...,4],
                avg_step_exposure_pp=100*d[...,12]/d[...,13])

def resample(w,x):
    # macOS Accelerate can leave spurious FP exceptions after a finite matrix product.
    with np.errstate(divide="ignore",over="ignore",invalid="ignore"):
        result=(w@x.reshape(len(x),-1)).reshape((len(w),)+x.shape[1:])
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[0],x.mean(0),atol=1.e-10,rtol=1.e-10)
    return result

def gather(container,values):
    for k,v in values.items():
        container[k]=v[0]
        container[k+'_lo'],container[k+'_hi']=np.quantile(v[1:],CI,axis=0)

def make_rows(cohort,phase,stats,trace,w):
    n=len(phase)
    rows=[]
    curves=resample(w,phase)
    onset=cross(curves)
    delta=onset-onset[:,:,[0]]
    phase_data={}
    gather(phase_data,dict(onset=onset,shift=delta))
    for j,beta in enumerate(FOCUS):
        for label,(indices,nsteps) in WIN.items():
            if j>0 and label!="all": continue
            cells=stats[:,:,:,j,indices,:]
            if label=='all': cells=cells.sum(-2)
            values={}
            for i in range(len(K)):
                if (j>0 or label!='all') and i!=6: continue
                sample=resample(w,cells[:,i])
                measures=describe(sample,nsteps)
                measures['B_minus_iid']=measures['B']-measures['B'][:,[0]]
                measures['excess_minus_iid_pp']=measures['excess_exposure_pp']-measures['excess_exposure_pp'][:,[0]]
                measures['reactivated_share_pct']=100*np.divide(
                    measures['excess_reactivated_per_step'],measures['excess_per_step'],
                    out=np.zeros_like(measures['excess_per_step']),where=measures['excess_per_step']!=0)
                gather(values,measures)
                for r_idx,r in enumerate(R):
                    base=dict(cohort=cohort,n=n,beta=beta,window=label,kappa=K[i],variance=V[i],
                              memory=TIMES[r_idx],r=r)
                    base.update({key:arr[i,r_idx] for key,arr in phase_data.items()})
                    base.update({key:arr[r_idx] for key,arr in values.items()})
                    if r_idx==0 or label=='first':
                        for key in ['reactivated_share_pct','reactivated_share_pct_lo','reactivated_share_pct_hi']:
                            base[key]=np.nan
                    rows.append(base)
    return rows

def curve_rows(cohort,trace,w):
    out=[]
    for j,r_idx in enumerate(HIGHLIGHTS):
        # Non-overlapping five-step bins, with the unselected first update kept separate.
        for start,stop in [(0,1),(1,5)]+[(a,a+5) for a in range(5,150,5)]:
            vals={}
            gather(vals,describe(resample(w,trace[:,j,start:stop].sum(1)),stop-start))
            out.append(dict(cohort=cohort,n=len(trace),memory=TIMES[r_idx],r=R[r_idx],
                            start=start+1,stop=stop,**vals))
    return out

def main():
    rows=[]
    lines=[]
    rng=np.random.default_rng(SEED)
    for name,(phase,stats,trace) in load().items():
        n=len(phase)
        # Independent draws for the new 1024-pair primary analysis. Resample the two
        # older sets separately when estimating their pooled replication intervals.
        strata=1 if name=='new' else 2
        m=n//strata
        w=np.vstack([np.ones(n),np.hstack([rng.multinomial(m,np.ones(m)/m,size=BOOT)
                                           for _ in range(strata)])])/n
        rows+=make_rows(name,phase,stats,trace,w)
        lines+=curve_rows(name,trace,w)
    all_df=pd.DataFrame(rows)
    all_df.to_csv(HERE/'summary.csv',float_format='%.10g',index=False)
    pd.DataFrame(lines).to_csv(HERE/'time_bins.csv',float_format='%.10g',index=False)
    sel=all_df[(all_df.beta==.135)&(all_df.window=='all')]
    top=sel[(sel.kappa==1.4)&sel.memory.isin([0.,3.,np.inf])]
    shown=['cohort','memory','B','B_lo','B_hi','B_history','B_within_layer','excess_per_step',
           'excess_per_step_lo','excess_per_step_hi','excess_exposure_pp','excess_exposure_pp_lo',
           'excess_exposure_pp_hi','relative_gain_pct','reactivated_share_pct','onset','shift',
           'shift_lo','shift_hi']
    top[shown].to_csv(HERE/'high_variance.csv',index=False,float_format='%.8g')
    print(top[shown].round(5).to_string(index=False))
    correlations=[]
    for c in ['new','original']:
        for band,selection in [('all_positive',sel.memory>0),('finite',np.isfinite(sel.memory)&(sel.memory>0)),
                               ('memory_3',sel.memory==3.),('frozen',np.isinf(sel.memory))]:
            d=sel[(sel.cohort==c)&selection]
            correlations.append(dict(cohort=c,band=band,cells=len(d),pearson_B_shift=d.B.corr(d['shift']),
                pearson_expected_B_shift=d.B_history.corr(d['shift']),
                pearson_excess_shift=d.excess_exposure_pp.corr(d['shift']),
                pearson_B_excess=d.B.corr(d.excess_exposure_pp)))
    # Two sets of trajectories allow an independent measurement of each axis.
    splits=[]
    for a,b in [('original','new'),('new','original')]:
        x=sel[(sel.cohort==a)&(sel.memory>0)].sort_values(['kappa','memory'])
        y=sel[(sel.cohort==b)&(sel.memory>0)].sort_values(['kappa','memory'])
        np.testing.assert_array_equal(x[['kappa','memory']].values,y[['kappa','memory']].values)
        splits.append(dict(mechanism=a,crossing=b,cells=len(x),
            pearson_B_shift=np.corrcoef(x.B,y['shift'])[0,1],
            pearson_excess_shift=np.corrcoef(x.excess_exposure_pp,y['shift'])[0,1]))
    pd.DataFrame(splits).to_csv(HERE/'independent_axes.csv',index=False,float_format='%.10g')
    cor=pd.DataFrame(correlations)
    print(cor.round(5).to_string(index=False))
    cor.to_csv(HERE/'correlations.csv',index=False,float_format='%.10g')

if __name__=='__main__':
    main()
