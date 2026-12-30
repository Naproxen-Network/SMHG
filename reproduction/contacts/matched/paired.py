"""Paired circular moving-block bootstrap, resampling entire time slices within day."""
import numpy as np
import pandas as pd
from forecast import OUT
from functools import lru_cache

@lru_cache(None)
def resamples(lengths,block,B=4000):
    rng=np.random.default_rng(614982+block)
    chunks=[]
    for n in lengths:
        start=rng.integers(n,size=(B,(n+block-1)//block))
        indices=(start[:,:,None]+np.arange(block))%n
        chunks.append(indices.reshape(B,-1)[:,:n]+sum([a.shape[1] for a in chunks]))
    return np.hstack(chunks)

def estimate(d,n,index):
    counts=n[index].sum(1)
    dif=d[index].sum(1)[counts>0]/counts[counts>0]
    return np.quantile(dif,[.025,.975]),len(dif)

def run():
    f=pd.read_csv(OUT/'origins.csv.gz')
    summaries,segments,attr=[],[],[]
    for (site,m,view,order,condition),g in f.groupby(['site','minutes','view','order','condition']):
        if condition not in ('all','prev_pos'):continue
        meta=dict(site=site,minutes=m,view=view,order=order,condition=condition)
        full='M20' if site=='school' else 'M1'
        idx=['day','block','target_bin']
        a=g.pivot(index=idx,columns='model',values='loss')
        n=g.pivot(index=idx,columns='model',values='n')
        assert np.all(n.values==n.values[:,0:1])
        ns=n.values[:,0]
        lengths=tuple(a.groupby(level='day').size())
        pairs=[('occ',full),('M0',full),('M0','occ')]
        if site=='school':pairs += [('M1','M20'),('M2','M20'),('M1','M2')]
        for u,v in pairs:
            contrast=dict(**meta,model_a=u,model_b=v)
            d=a[u]-a[v]
            p=pd.DataFrame({'d':d,'n':ns})
            for by in [['day'],['day','block']]:
                part=p.groupby(level=by).sum().reset_index()
                for row in part.itertuples():
                    segments.append(dict(**contrast,day=row.day,block=getattr(row,'block','whole'),n=row.n,
                        difference_s=row.d/row.n if row.n>0 else np.nan))
            info=dict(**contrast,n=ns.sum(),difference_s=d.sum()/ns.sum(),blocks_won=(part.d>1e-9).sum(),
                      blocks_lost=(part.d< -1e-9).sum(),blocks_tied=(abs(part.d)<=1e-9).sum())
            for b in (6,12,24,48):
                ci,k=estimate(d.to_numpy(),ns,resamples(lengths,b))
                info.update({f'lo_{5*b}m':ci[0],f'hi_{5*b}m':ci[1],f'valid_{b}':k})
            summaries.append(info)
    for (site,m,view,order),g in f.groupby(['site','minutes','view','order']):
        a=g.groupby(['condition','model']).loss.sum().unstack()
        ns=g[g.model=='M0'].groupby('condition').n.sum()
        full='M20' if site=='school' else 'M1'
        for c in a.index:
            total=a.loc['all','M0']-a.loc['all',full]
            attr.append(dict(site=site,minutes=m,view=view,order=order,condition=c,n=ns[c],
                        occurrence_gain_s=(a.loc[c,'M0']-a.loc[c,'occ'])/ns['all'],
                        duration_gain_s=(a.loc[c,'occ']-a.loc[c,full])/ns['all'],
                        total_gain_share=(a.loc[c,'M0']-a.loc[c,full])/total,
                        duration_gain_share=(a.loc[c,'occ']-a.loc[c,full])/total))
    df=pd.DataFrame(summaries)
    df.to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(segments).to_csv(OUT/'paired_blocks.csv',index=False)
    pd.DataFrame(attr).to_csv(OUT/'decomposition.csv',index=False)
    print(df.query("(view=='catalog' or site=='ward') and condition=='all' and (model_a=='occ' or (order=='all' and minutes==5))").iloc[:,:20].to_string(index=False))

if __name__=='__main__':run()
