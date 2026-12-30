"""Conditional QS peaks on the exact Fig. 7 incidence, independent edge weights."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile
import subprocess
import os
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyze import LABEL,MODES,summary
sys.path.insert(0,str(HERE.parents[2]))
from core.smhg_model import SMHG
GRAPH=SMHG(200,2,100,avg_size=5,seed=99)

# All rates and protocols paired within each run, fixed topology.
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fine',action='store_true',help='Independent localized grid and random tapes for a resolution check')
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    fine=args.fine
    runs=64
    ng,low,step,seed=(53,.095,.001,5206741) if fine else (37,.055,.005,3491989)
    folder=HERE/'fine' if fine else HERE
    folder.mkdir(exist_ok=True)
    if not args.analyze_only:
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            exe=tmp/'qs'
            subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17',str(HERE.parent/'qs_kernel.cpp'),'-o',str(exe)],check=True)
            graphfile=tmp/'graph'
            with graphfile.open('w') as f:
                print(200,100,file=f)
                for edges in GRAPH.hyperedges.values():
                    for edge in edges:print(len(edge),*edge,file=f)
                # Ignored by independent-edge protocol.
                print(*np.zeros(100),file=f)
            def run(r):
                subprocess.run([exe,graphfile,folder/f'run_{r:02d}.csv',str(seed+r), '1200','1800',str(ng),str(low),str(step),'fig7'],check=True)
            with ThreadPoolExecutor(max_workers=5) as pool: list(pool.map(run,range(runs)))
    rows=[]
    for r in range(runs):
        raw=np.genfromtxt(folder/f'run_{r:02d}.csv',names=True,delimiter=',')
        assert len(raw)==4*ng*2
        grid=np.unique(raw['beta'])
        arr=np.stack([raw['mean_count'],raw['mean_squared_count']],axis=-1).reshape(4,-1,2,2)
        mean,second=np.moveaxis(np.concatenate((arr.mean(axis=2,keepdims=True),arr),axis=2),-1,0)
        rows.append((second-mean**2)/mean)
    traces=np.asarray(rows)[:,None] # resample independent trajectories, conditional on graph
    draw=np.random.default_rng(786130).integers(runs,size=(5000,runs))
    result={label:summary(grid,traces[...,i],draw) for i,label in enumerate(LABEL)}
    for block in result.values():block['paired_trajectories']=block.pop('groups')
    result['deck']='Independent Beta(0.4,1) weights, no realized-mean constraint'
    result['retention']=float(np.exp(-.1))
    result['grid_step']=step
    result['base_seed']=seed
    result['initial_nodes']=8
    # Keep the NumPy 2 spelling of archived vertex IDs on older NumPy releases.
    records = []
    for layer, edges in GRAPH.hyperedges.items():
        for edge in edges:
            members = ', '.join(f'np.int64({int(vertex)})' for vertex in edge)
            records.append(f'({layer}, ({members}))')
    result['sha256_incidence_nul_separated_layer_index_members']=hashlib.sha256(
        '\0'.join(records).encode()).hexdigest()
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savetxt(folder/'curves.csv',np.c_[grid,traces.mean(axis=(0,1))[:,:,0].T],delimiter=',',
               header='beta,'+','.join(MODES),comments='')
if __name__=='__main__':main()
