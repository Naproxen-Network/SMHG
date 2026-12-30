"""First 2% crossings of pooled curves. Resample replicate indices within each independent cohort."""
from pathlib import Path
import csv,gzip,json,hashlib
import numpy as np
base=Path(__file__).resolve().parent
d=base/'inputs';o=base/'runs'
plan=json.loads((base/'plan.json').read_text());N=plan['per_batch'];B=plan['bootstrap'];nb=plan['batch_count']
ref=json.loads((d/'primary.json').read_text())
modes=plan['settings']['modes']
keys=list(plan['networks'])
A={k:np.full((N,len(modes),13),-1,dtype=np.int64) for k in keys}
with gzip.open(d/'primary.csv.gz','rt') as f:
    it=csv.reader(f);next(it)
    for lab,r,m,k,y in it:A[lab][int(r),modes.index(m),int(k)]=int(y)
def crossing(arr,beta):
    hi=arr>0.02
    r=hi.argmax(-1)
    assert (r>0).all()
    lo=np.take_along_axis(arr,(r-1)[...,None],-1)[...,0]
    up=np.take_along_axis(arr,r[...,None],-1)[...,0]
    return beta[r-1]+(0.02-lo)*(beta[r]-beta[r-1])/(up-lo)
def save(f,rows):
    with (base/(f+'.csv')).open('w',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
batches=[]; stats=[]; pooled=[]; leave=[]
for lab,spec in plan['networks'].items():
    beta=np.array(spec['grid'])
    graph=(d/(lab+'.txt')).read_bytes().split(b'\n',2)
    assert np.array_equal(beta,np.fromstring(graph[1],sep=' ')) and hashlib.sha256(graph[2]).hexdigest()==spec['incidence_sha256']
    a=np.stack([A[lab]]+[np.loadtxt(o/f'{lab}_{i:02}.csv.gz',delimiter=',',skiprows=1,dtype=int)[:,-1].reshape(N,len(modes),13) for i in range(1,nb+1)])
    assert a.min()>=0 and a.max()<=50*spec['nodes'] and (np.diff(a,axis=-1)>=0).all()
    a=a[:,:,:4,:].astype(float)
    norm=50*spec['nodes']
    est=crossing(a.mean(axis=1)/norm,beta)
    for j,v in enumerate(est):
        if j==0:assert np.allclose(v,[ref['networks'][lab]['thresholds'][m]['estimate'] for m in modes[:4]],rtol=0,atol=1.e-13)
        batches.append(dict(network=lab,batch=j,seed=([spec['original_seed']]+spec['seeds'])[j],**dict(zip(modes[:4],v)),persistent_minus_iid=v[2]-v[1]))
        sub=crossing(np.delete(a,j,axis=0).mean((0,1))/norm,beta)
        leave.append(dict(network=lab,omitted=j,**dict(zip(modes[:4],sub)),persistent_minus_iid=sub[2]-sub[1]))
    rng=np.random.default_rng(spec['bootstrap_seed'])
    orig=np.zeros((B,4,13));new=np.zeros_like(orig)
    for j,block in enumerate(a):
        w=rng.multinomial(N,np.ones(N)/N,size=B)
        dest=new if j else orig
        sums=np.einsum('bi,imk->bmk',w.astype(float),block,optimize=False)
        assert np.isfinite(sums).all() and sums.min()>=0 and sums.max()<=N*norm
        dest+=sums
    for name,raw,boot in [('new',a[1:],new),('pooled',a,orig+new),('original',a[:1],orig)]:
        curves=raw.mean((0,1))/norm
        num=raw.shape[0]*N
        v=crossing(curves,beta);sample=crossing(boot/(num*norm),beta)
        for k,rate in enumerate(beta):
            pooled.append(dict(network=lab,cohort=name,n=num,beta=rate,**dict(zip(modes[:4],curves[:,k]))))
        for i,j in [(2,1),(1,0),(3,0)]:
            x=sample[:,i]-sample[:,j]
            lo,hi,adjlo,adjhi=np.percentile(x,[2.5,97.5,2.5/6,100-2.5/6])
            stats.append(dict(network=lab,cohort=name,n=num,**dict(zip(modes[:4],v)),contrast=modes[i]+'_minus_'+modes[j],delta=v[i]-v[j],lo=lo,hi=hi,adjlo=adjlo,adjhi=adjhi,var=x.var(ddof=1),valid=len(x)))
            if i==2:
                print(f'{lab:10} {name:10}',num,' '.join(f'{k:.7f}' for k in v),f'| x1000 {1000*(v[i]-v[j]):+.3f} [{lo*1000:.3f},{hi*1000:.3f}] corrected [{adjlo*1000:.3f},{adjhi*1000:.3f}]',flush=True)
    print(lab,'lower in',int((est[1:,2]<est[1:,1]).sum()),'of 8 new batches')
save('estimates',stats);save('batches',batches);save('curves',pooled);save('leave_one_batch_out',leave)
