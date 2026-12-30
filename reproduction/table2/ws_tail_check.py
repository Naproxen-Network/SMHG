"""Diagnostic only. Check precision at the WS endpoint nearest zero with ten times the draws."""
from pathlib import Path
import csv,gzip,json
import numpy as np
p=Path(__file__).resolve().parent
plan=json.loads((p/'plan.json').read_text())
s=plan['networks']['WS']
u=np.zeros((192,5,13),dtype=int)-1
with gzip.open(p/'inputs'/'primary.csv.gz','rt') as f:
    for l,r,m,k,y in csv.reader(f):
        if l=='WS':u[int(r),plan['settings']['modes'].index(m),int(k)]=int(y)
a=np.stack([u]+[np.loadtxt(p/'runs'/f'WS_{j:02}.csv.gz',skiprows=1,delimiter=',',dtype=int)[:,-1].reshape(192,5,13) for j in range(1,9)])[:,:,1:3,:]
grid=np.array(s['grid']);rng=np.random.default_rng(67214475)
def cross(c):
    r=(c>0.02).argmax(-1);assert r.min()>0
    x=np.take_along_axis(c,(r-1)[...,None],axis=-1)[...,0];y=np.take_along_axis(c,r[...,None],axis=-1)[...,0]
    return grid[r-1]+(0.02-x)*(grid[r]-grid[r-1])/(y-x)
results=[]
for j in range(10):
    c=np.zeros((12000,2,13))
    for x in a:
        weights=rng.multinomial(192,np.ones(192)/192,size=12000)
        c+=np.einsum('bi,imk->bmk',weights.astype(float),x.astype(float),optimize=False)
    z=cross(c/(9*192*50*s['nodes']))
    results.extend(z[:,1]-z[:,0])
print('WS pooled 120,000-draw adjusted CI',np.percentile(results,[2.5/6,100-2.5/6]))
