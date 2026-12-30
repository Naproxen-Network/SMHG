from pathlib import Path
import sys, json, hashlib, os, csv, gzip
import numpy as np
base=Path(__file__).resolve().parent
src=base.parent/'six_networks'
sys.path.insert(0,str(base.parent))
sys.path.insert(0,str(src))
import r12b_six_networks as legacy
assert (base/'kernel.cpp').read_bytes()==(src/'r12b_six_network_kernel.cpp').read_bytes()
ref=json.loads((src/'r12b_six_networks.json').read_text())
assert ref['settings']['runs']==192 and ref['settings']['steps']==200 and ref['settings']['modes']==list(legacy.MODES)
d=base/'inputs';d.mkdir(exist_ok=True)
plan=dict(batch_count=8,per_batch=192,confidence_level=0.95,bootstrap=12000,primary="All 8 new batches pooled at each rate. Difference of first linearly interpolated crossings of 0.02 (persistent minus independent).",secondary="All 8 batches plus original 192. Do not combine with different grids or the layer-permutation control.",settings=ref['settings'],networks={})
for i,(label,g) in enumerate(zip(legacy.NETWORKS,legacy.original_graphs())):
    n=ref['networks'][label]
    inc=''.join(' '.join(map(str,[layer,len(e),*e]))+'\n' for layer,edges in sorted(g.hyperedges.items()) for e in edges)
    assert hashlib.sha256(inc.encode()).hexdigest()==n['incidence_sha256'],label
    beta=n['grid']
    assert len(beta)==13 and g.n==n['nodes']
    (d/(label+'.txt')).write_text(f"{g.n} {sum(n['edges'])} {g.L} {len(beta)}\n"+' '.join(map(str,beta))+'\n'+inc)
    plan['networks'][label]=dict(nodes=g.n,edges=n['edges'],grid=beta,incidence_sha256=n['incidence_sha256'],original_seed=n['simulation_seed'],seeds=[202612270+10*j+i for j in range(8)],bootstrap_seed=6197200+i)
    print(label,'checked')
import shutil
shutil.copyfile(src/'r12b_six_network_runs.csv.gz',d/'primary.csv.gz')
shutil.copyfile(src/'r12b_six_networks.json',d/'primary.json')
(base/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
