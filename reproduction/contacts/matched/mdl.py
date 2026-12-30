"""Conditional codes. Refit on the SI likelihood grid, or encode the rounded score fits.
For matched occ share M20's r and use the positive conditional of the same smoothed law.
"""
import numpy as np
import pandas as pd
from forecast import load,histogram,OUT,SRC,fit

def counts(w,t,days):
    j=np.where(np.isin(t[1:],days)&(t[:-1]==t[1:]))[0]
    x,y=w[j],w[j+1]
    repeats=histogram(np.where(x==y,y,-1))
    binary=np.stack([((x==0)&(y==0)).sum(0),((x>0)&(y>0)).sum(0)],axis=1)
    return histogram(y),repeats,binary

def sufficient(stats,ix,occ,probs):
    total,same,alive=stats
    rr=alive[ix] if occ else same[ix]
    p=probs[ix]
    if occ:p=np.column_stack([p[:,0],p[:,1:].sum(1)])
    switches=total[ix].sum()-rr.sum()
    mask=rr>0
    return rr[mask],1./p[mask]-1,switches

def savings(r,rr,a,k):
    return (rr*np.log2(1+r*a)).sum()+k*np.log2(1-r)

def best(b,s):
    # Concavity in r allows exact discrete search.
    lo,hi=0,2**b-1
    while lo<hi:
        m=(lo+hi)//2
        if savings(m/2**b,*s)<savings((m+1)/2**b,*s):lo=m+1
        else:hi=m
    return lo/2**b

def main():
    w,seen,hi,layer,t=load('school')
    _,_,fitted=fit('school',w,seen,hi,layer,t,[])
    rows,coef=[],[]
    for subset,mask in [('seen',seen),('replicate_SI',seen&hi)]:
        z=w[:,mask]
        groups={'M0':np.zeros(z.shape[1],int),'M1':np.zeros(z.shape[1],int),
                'M2':hi[mask].astype(int),'M20':layer[mask]*2+hi[mask],
                'occ':layer[mask]*2+hi[mask]}
        if subset=='replicate_SI':groups={'M0':groups['M0'],'M1':groups['M1'],'M10':layer[mask]}
        tr=histogram(z[t<3])
        priors={'Jeffreys':np.full(16,.5),'uniform_one':np.full(16,1/16),
                'pooled_one':(tr.sum(0)+.5)/(tr.sum()+8)}
        data=[counts(z,t,g) for g in ([0,1,2],[3],[4])]
        for prior,counts0 in priors.items():
            p=(tr+counts0)/(276+counts0.sum())
            np.testing.assert_allclose(p.sum(1),1)
            iid=-np.array([(d[0]*np.log2(p)).sum() for d in data])
            for b in (4,7,10):
                for method in (['MLE','rounded_LS'] if subset=='seen' else ['MLE']):
                    full={}
                    for model,labels in groups.items():
                        if method=='rounded_LS' and model not in fitted:continue
                        occ=model.startswith('occ')
                        cuts=np.unique(labels)
                        cost=b*len(cuts) if model!='M0' else 0
                        bits=iid.copy()
                        for j in cuts:
                            ix=labels==j
                            info=[sufficient(d,ix,occ,p) for d in data]
                            if model=='M0':r=0.
                            elif model=='occ':r=full[j]
                            elif method=='MLE':r=best(b,info[0])
                            else:r=np.clip(np.rint(fitted[model][0][mask][ix][0]*2**b),0,2**b-1)/2**b
                            if model=='M20':full[j]=r
                            bits-=np.array([savings(r,*s) for s in info])
                            coef.append(dict(view=subset,prior=prior,b=b,fit=method,model=model,stratum=j,r=r))
                        rows.append(dict(view=subset,prior=prior,b=b,fit=method,model=model,n=z.shape[1]*214,
                           train_bits=bits[0],Dec05=bits[1],Dec06=bits[2],parameter_bits=cost,
                           total_bits=bits[1:].sum()+cost))
    df=pd.DataFrame(rows)
    old=pd.read_csv(SRC/'school/conditional_codes.csv')
    checks=[]
    for a in old.itertuples():
        name={'pooled':'M1','layer':'M10','independent':'M0'}[a.model]
        new=df[(df['view']=='replicate_SI')&(df.model==name)&(df.prior==a.prior)&(df.b==a.precision)]
        checks.append(abs(new.total_bits.item()-a.conditional_total_bits))
    print('original MDL comparison',len(checks),max(checks))
    assert len(checks)==27 and max(checks)<1e-6
    print(df[df['view']=='seen'].pivot(index=['fit','prior','b'],columns='model',values='total_bits').round(2).to_string())
    df.to_csv(OUT/'description_lengths.csv',index=False)
    pd.DataFrame(coef).to_csv(OUT/'code_params.csv',index=False)
if __name__=='__main__':main()
