import subprocess,json,sys,tempfile,os,time,csv,gzip,io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
d=base/'inputs';o=base/'runs';o.mkdir(exist_ok=True)
plan=json.loads((base/'plan.json').read_text());N=plan['per_batch'];t=time.monotonic()
modes=plan['settings']['modes']
data={k:np.zeros((N,len(modes),13),dtype=int)-1 for k in plan['networks']}
with gzip.open(d/'primary.csv.gz','rt') as f:
    it=csv.reader(f);next(it)
    for lab,r,m,k,y in it:data[lab][int(r),modes.index(m),int(k)]=int(y)
def simulate(job):
    label,j=job;n=plan['networks'][label]
    runs=8 if j<0 else N
    seed=n['original_seed'] if j<0 else n['seeds'][j]
    name=f'{label}_{j+1:02}'
    fn=temp/(name+'.csv')
    dest=o/(name+'.csv.gz')
    if j>=0 and dest.exists():return
    subprocess.run([str(exe),str(d/(label+'.txt')),str(fn),str(runs),str(seed)],check=True)
    raw=np.loadtxt(fn,skiprows=1,delimiter=',',dtype=int)
    assert raw.shape==(runs*5*13,4)
    assert np.array_equal(np.arange(runs*5*13),raw[:,0]*65+raw[:,1]*13+raw[:,2])
    x=raw[:,-1].reshape(runs,5,13)
    assert (np.diff(x,axis=-1)>=0).all()
    assert x.max()<=50*n['nodes'] and x.min()>=0
    if j<0:
        assert np.array_equal(x,data[label][:runs]),label
    else:
        dest.write_bytes(gzip.compress(fn.read_bytes(),mtime=0))
    print(f'{time.monotonic()-t:.1f}s {name} seed {seed} '+('archive matched' if j<0 else 'saved'),flush=True)
with tempfile.TemporaryDirectory() as td:
    temp=Path(td);exe=temp/'paired'
    subprocess.run([os.getenv("CXX","c++"),'-O3','-std=c++17',str(base/'kernel.cpp'),'-o',str(exe)],check=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('JOBS','7'))) as pool:
        order=['House','Senate','Synthetic','ER','BA','WS']
        list(pool.map(simulate,[(lab,-1) for lab in order]))
        list(pool.map(simulate,[(lab,b) for b in range(plan['batch_count']) for lab in order]))
