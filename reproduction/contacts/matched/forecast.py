"""Matched forecasts. Units within arrays: 20-second frames. Use a day boundary only for school observations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

import os

SRC = Path(os.environ['CONTACT_RUN'])
OUT = SRC / 'matched'
SCHOOL = SRC / 'school'
WARD = SRC / 'ward'


def load(site):
    if site=='school':
        d=np.load(SCHOOL/'contacts_5min.npz')
        w=np.rint(15*d['weights'].T).astype(np.int16)
        t=d['bin_day']
        seen=d['train_group_mask']
        assert np.array_equal(seen,w[t<3].any(axis=0))
        return w,seen,d['group_sizes']>=3, d['group_layer'].astype(int),t
    d=np.load(WARD/'arrays.npz')
    assert int(d['train_end'])==576 and int(d['val_end'])==864
    w=d['seconds']//20
    seen=w[:576].any(axis=0)
    assert (d['seconds']%20==0).all() and seen.sum()==320
    return w[:,seen],np.ones(320,bool),d['member'][seen].sum(1)>=3,None,None

def histogram(w):
    return np.stack([(w==k).sum(axis=0) for k in range(16)],axis=1)

class Marginal:
    def __init__(self,tr):
        self.mass=histogram(tr)/len(tr)
        self.surv=np.cumsum(self.mass[:,::-1],axis=1)[:,:15][:,::-1]
        self.p=self.surv[:,0]
        self.mean=self.surv.sum(1)
        self.sq=(self.surv**2).sum(1)
        self.partial=np.c_[np.zeros(tr.shape[1]),np.cumsum(self.surv,axis=1)]
        self.idx=np.arange(tr.shape[1])

    def fit_terms(self,x,y,occ=False):
        # Inner products <D,T-F> and <D,D>, D = retained survival - empirical survival
        fy=self.partial[self.idx,y]
        if occ:
            delta=(x>0)/np.where(self.p>0,self.p,1)-1
            return ((fy-self.sq)*delta).sum(0),(self.sq*delta**2).sum(0)
        fx=self.partial[self.idx,x]
        return (np.minimum(x,y)-fx-fy+self.sq).sum(0),(x-2*fx+self.sq).sum(0)

    def score(self,x,y,q,occ):
        # Survival G_i = a F_i + b 1{x>=i}; score = 20 sum_i (G_i - 1{y>=i})^2
        q=q[None,:]
        a,b=1-q,q
        if occ:
            a=a+q*(x>0)/np.where(self.p>0,self.p,1)
            b=0.
        fy=self.partial[self.idx,y]
        loss=y+a*a*self.sq-2*a*fy
        if not occ:
            loss+=2*a*b*self.partial[self.idx,x]+b*b*x-2*b*np.minimum(x,y)
        error=(a*self.mean+b*x-y)*20
        positive=a*self.p+b*(x>0)
        assert loss.min()>-1e-9 and positive.max()<=1+1e-12
        return 20*loss,error**2,(positive-(y>0))**2,positive

def regress(terms,strat,seen,cap=0.999):
    n,d=terms
    fit=np.zeros(len(seen))
    for j in np.unique(strat[seen]):
        ix=seen&(strat==j)
        fit[ix]=np.clip(n[ix].sum()/d[ix].sum(),0.,cap) if d[ix].sum() else 0
    return fit

def fit(site,w,seen,hi,layer,t,params):
    train=t<3 if site=='school' else np.arange(len(w))<576
    transitions=np.where(train[1:]&(t[1:]==t[:-1]))[0] if site=='school' else np.arange(575)
    f=Marginal(w[train])
    x,y=w[transitions],w[transitions+1]
    mse=(((x-f.mean)*(y-f.mean)).sum(0),((x-f.mean)**2).sum(0))
    crps=f.fit_terms(x,y)
    groups={'M1':np.zeros(len(hi),int)}
    if site=='school': groups['M2']=hi.astype(int)
    if site=='school': groups['M20']=layer*2+hi
    models={'M0':(np.zeros(len(hi)),False)}
    for name,labels in groups.items():
        r=regress(mse if site=='school' else crps,labels,seen)
        models[name]=(r,False)
        for j in np.unique(labels[seen]):
            ix=(labels==j)&seen
            params.append(dict(site=site,model=name,stratum=j,n=ix.sum(),r=r[ix][0]))
    base='M20' if site=='school' else 'M1'
    r=models[base][0]
    models['occ']=(r,True)
    if site=='school':
        old=np.load(SCHOOL/'results/fitted_model.npz')
        assert np.max(abs(old['retention']-r))<1e-6
        assert seen.sum()==5889 and (seen&hi).sum()==1608
    else:assert abs(r[0]-0.43720978524092646)<1e-10
    return f,base,models

def check_law(f,x,y,q,occ,loss,known):
    i,j=np.nonzero((x>0)&known)
    # Check full discrete CDF on positive origins and a sample of zeros.
    i=np.r_[i,np.arange(3000)%len(x)]
    j=np.r_[j,np.arange(3000)%len(known)]
    pm=f.mass[j]
    H=np.eye(16)[x[i,j]]
    if occ:
        pos=(x[i,j]>0)&known[j]
        H[pos]=pm[pos]/f.p[j[pos],None]
        H[pos,0]=0
    mass=(1-q[j,None])*pm+q[j,None]*H
    np.testing.assert_allclose(mass.sum(1),1,atol=1e-12)
    ref=20*np.sum((mass.cumsum(1)[:,:15]-(y[i,j,None]<=np.arange(15)))**2,axis=1)
    np.testing.assert_allclose(ref,loss[i,j],atol=1e-9)

def durations(f,x,y,q,hi,site,h,days,rows):
    # Diagnostic: only score positive durations after conditioning the forecast
    # on a future contact. Excludes training-unseen groups. No information used for fitting.
    i,j=np.nonzero((x>0)&(y>0)&(f.p>0))
    survival=f.surv[j]/f.p[j,None]
    prob=q[j]/(q[j]+(1-q[j])*f.p[j])
    atom=x[i,j,None]>np.arange(15)
    pred=(1-prob[:,None])*survival+prob[:,None]*atom
    obs=y[i,j,None]>np.arange(15)
    occ=20*((survival-obs)**2).sum(1)
    full=20*((pred-obs)**2).sum(1)
    for label,m in [('all',np.ones(len(j),bool)),('dyad',~hi[j]),('higher',hi[j])]:
        for day in ['pooled',*np.unique(days)]:
            use=m if day=='pooled' else m&(days[i]==day)
            if use.any():
                rows.append(dict(site=site,minutes=5*h,order=label,period=day,n=use.sum(),
                    fraction_exact=(x[i,j]==y[i,j])[use].mean(),atom_probability=prob[use].mean(),
                    full_positive_crps=full[use].mean(),occ_positive_crps=occ[use].mean(),
                    occ_minus_full=(occ-full)[use].mean()))

def evaluate(site,params,records,diagnostics,checks):
    w,seen,hi,layer,t=load(site)
    f,base,models=fit(site,w,seen,hi,layer,t,params)
    for h in [1,3,6]:
        if site=='school':
            target=np.where((t[h:]>=3)&(t[h:]==t[:-h]))[0]+h
            days=np.array(['Dec05','Dec06'])[t[target]-3]
            slot=np.r_[np.arange(108-h),np.arange(108-h)]
        else:
            target=np.arange(864,len(w))
            days=np.repeat('ward',len(target))
            slot=np.arange(len(target))
        x,y=w[target-h],w[target]
        block=slot//(12 if site=='school' else 48)
        views=[('seen',seen)]
        if site=='school':views.append(('catalog',np.ones(len(hi),bool)))
        durations(f,x,y,models[base][0]**h,hi,site,h,days,diagnostics)
        for model,(r,occ) in models.items():
            q=r**h
            loss,sq,brier,p=f.score(x,y,q,occ)
            if model in (base,'occ'):
                check_law(f,x,y,q,occ,loss,seen)
                if model==base:
                    refp=p.copy()
                    refl=loss.copy()
                else:
                    check=dict(site=site,minutes=h*5,max_prob_diff=np.max(abs(p-refp)),
                         max_crps_diff_prev0=np.max(abs(refl[x==0]-loss[x==0])))
                    assert max(check['max_prob_diff'],check['max_crps_diff_prev0'])<1e-10
                    checks.append(check)
            for view,mask in views:
                for order,sub in [('all',mask),('higher',mask&hi),('dyad',mask&~hi)]:
                    parts={'all':None,'prev_pos':x[:,sub]>0}
                    if model in ('M0',base,'occ'):
                        parts.update({'prev0_now0':(x[:,sub]==0)&(y[:,sub]==0),
                                      'prev0_now_pos':(x[:,sub]==0)&(y[:,sub]>0),
                                      'prev_pos_now0':(x[:,sub]>0)&(y[:,sub]==0),
                                      'prev_pos_now_pos':(x[:,sub]>0)&(y[:,sub]>0)})
                    arrays=[z[:,sub] for z in (loss,sq,brier)]
                    for cond,select in parts.items():
                        n=sub.sum() if select is None else select.sum(1)
                        totals=[z.sum(1) if select is None else (z*select).sum(1) for z in arrays]
                        records.append(pd.DataFrame(dict(site=site,minutes=h*5,view=view,order=order,condition=cond,
                             model=model,day=days,target_bin=target,block=block,n=n,loss=totals[0],sse=totals[1],bs=totals[2])))

KEY=['site','minutes','view','order','condition','model']
def group_scores(data,by):
    table=data.groupby(KEY+by,as_index=False)[['n','loss','sse','bs']].sum()
    table=table[table.n>0].copy()
    table['crps']=table.loss/table.n
    table['rmse']=np.sqrt(table.sse/table.n)
    table['brier']=table.bs/table.n
    return table.drop(columns=['loss','sse','bs'])

def verify(daily):
    scores=json.loads((SCHOOL/'results/empirical_results.json').read_text())['contact_forecast']
    wd=pd.read_csv(WARD/'forecast_scores.csv')
    errs=[]
    for a in daily[daily.condition=='all'].itertuples():
        if a.site=='school' and a.model in ('M0','M20'):
            name='iid_smhg' if a.model=='M0' else 'persistent_smhg'
            s='all' if a.view=='catalog' else 'training_groups'
            s={'all':'','dyad':'dyads_','higher':'higher_order_'}[a.order]+s
            v=next(row for row in scores if row['horizon_bins']==a.minutes//5 and row['model']==name and
                   row['day']==(3 if a.day=='Dec05' else 4) and row['subset']==s)
            assert v['count']==a.n
            errs.append(abs(a.crps-300*v['crps']))
            assert abs(a.rmse-300*np.sqrt(v['mse']))<1e-5 and abs(a.brier-v['brier'])<1e-8
        if a.site=='ward' and a.model in ('M0','M1') and a.order!='dyad' and a.minutes==5:
            name='iid_empirical' if a.model=='M0' else 'shared_memory'
            subset='all' if a.order=='all' else 'size3plus'
            v=wd[(wd.model==name)&(wd.split=='test')&(wd.subset==subset)].iloc[0]
            errs.append(abs(a.crps-v.crps_s))
            assert abs(a.rmse-v.rmse_s)<1e-8
    assert len(errs)==76 and max(errs)<1e-6
    return dict(original_scores=len(errs),max_original_crps_difference_s=max(errs))

if __name__=='__main__':
    params,records,diagnostics,checks=[],[],[],[]
    for site in ('school','ward'): evaluate(site,params,records,diagnostics,checks)
    raw=pd.concat(records,ignore_index=True)
    out=group_scores(raw,[])
    daily=group_scores(raw,['day'])
    print(out[(out.condition=='all')&(out.minutes==5)&(out.order=='all')].to_string(index=False))
    print(pd.DataFrame(diagnostics).query("period=='pooled'").to_string(index=False))
    result=verify(daily)
    result['consistency']=checks
    print(result)
    (OUT/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    pd.DataFrame(params).to_csv(OUT/'params.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'conditional_positive_duration.csv',index=False)
    out.to_csv(OUT/'scores.csv',index=False)
    daily.to_csv(OUT/'days.csv',index=False)
    group_scores(raw,['day','block']).to_csv(OUT/'blocks.csv',index=False)
    raw.to_csv(OUT/'origins.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
