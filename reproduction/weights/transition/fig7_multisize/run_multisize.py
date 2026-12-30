"""Controlled two-size ensemble following the marginal law and density of Fig. 7."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import subprocess
import os
import sys
import argparse
import json
import csv
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyze import prepare,summary,LABEL,MODES
sys.path.insert(0,str(HERE.parents[2]))
from core.smhg_model import SMHG

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--analyze-only', action='store_true')
    if not parser.parse_args().analyze_only:
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);exe=tmp/'qs'
            subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17',str(HERE.parent/'qs_kernel.cpp'),'-o',str(exe)],check=True)
            tasks=[]
            for n in [200,400]:
                for g in range(12):
                    graph=SMHG(n,2,n//2,avg_size=5,seed=903149+n*10+g)
                    file=tmp/f'graph_{n}_{g}'
                    with file.open('w') as f:
                        print(n,n//2,file=f)
                        for edges in graph.hyperedges.values():
                            for edge in edges:print(len(edge),*edge,file=f)
                        print(*np.zeros(n//2),file=f)
                    for r in range(3):
                        tasks.append([exe,file,HERE/f'n{n}_g{g}_r{r}.csv',str(813716+n*1000+g*100+r),
                                      '1000','1600','53','.065','.0025','fig7'])
            def run(task): subprocess.run(task,check=True)
            with ThreadPoolExecutor(max_workers=5) as pool: list(pool.map(run,tasks))
    results={};curves=[]
    for n in [200,400]:
        grid,traces=prepare(HERE,n)
        assert traces.shape==(12,3,4,53,3)
        graphdraw=np.random.default_rng(327919+n).integers(12,size=(5000,12))
        results[n]={lab:summary(grid,traces[...,i],graphdraw) for i,lab in enumerate(LABEL)}
        for i,b in enumerate(grid):
            for j,mode in enumerate(MODES):
                curves.append([n,b,mode,*traces[:,:,j,i,:].mean(axis=(0,1))])
    (HERE/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    with (HERE/'curves.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['nodes','beta','mode',*LABEL]);w.writerows(curves)
if __name__=='__main__':main()
