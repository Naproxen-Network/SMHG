"""Two-size independent QS susceptibility check. The graph generator is the manuscript's."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import subprocess
import os
import tempfile

import numpy as np
from scipy.special import betaincinv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core.smhg_model import SMHG

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--graphs',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--burn',type=int,default=800)
    parser.add_argument('--sample',type=int,default=1000)
    parser.add_argument('--name',default='production')
    parser.add_argument('--seed-offset',type=int,default=0)
    args=parser.parse_args()
    target=HERE/args.name
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        exe=tmp/'qs'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17',str(HERE/'qs_kernel.cpp'),'-o',str(exe)],check=True)
        jobs=[]
        for n in [150,300]:
            m=2*n//3
            u=(np.arange(m)+.5)/m
            deck=betaincinv(.4,1.,u)
            deck+=2/7-deck.mean()
            assert min(deck)>=0 and max(deck)<=1
            for graph in range(args.graphs):
                fit=SMHG(n,2,m,avg_size=6,seed=275032+n*20+graph+args.seed_offset)
                graphfile=tmp/f'g{n}_{graph}'
                with graphfile.open('w') as f:
                    print(n,m,file=f)
                    for edges in fit.hyperedges.values():
                        for edge in edges: print(len(edge),*edge,file=f)
                    print(*deck,file=f)
                for r in range(args.repeats):
                    out=target/f'n{n}_g{graph}_r{r}.csv'
                    seed=1300000+n*1000+graph*20+r+args.seed_offset
                    jobs.append([exe,graphfile,out,str(seed),str(args.burn),str(args.sample),'33','.035','.005'])
        def run(job): subprocess.run(job,check=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool: list(pool.map(run,jobs))
if __name__=='__main__': main()
