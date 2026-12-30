"""Peak of the graph-averaged within-trajectory QS susceptibility; paired graph bootstrap."""
import argparse, csv, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MODES=['constant','iid','persistent','frozen']
LABEL=['full_window','first_half','second_half']

def prepare(folder,n):
    paths=sorted(folder.glob(f'n{n}_g*_r*.csv'))
    traces={}
    for path in paths:
        _,g,r=path.stem.split('_')
        raw=np.genfromtxt(path,delimiter=',',names=True)
        arr=np.stack([raw['mean_count'],raw['mean_squared_count']],axis=-1).reshape(4,-1,2,2)
        grid=np.unique(raw['beta'])
        both=arr.mean(axis=2,keepdims=True)
        moments=np.concatenate((both,arr),axis=2)
        mean,second=np.moveaxis(moments,-1,0)
        traces[int(g[1:]),int(r[1:])]=((second-mean**2)/mean)
    gids=sorted({g for g,r in traces})
    ids=sorted({r for g,r in traces})
    return grid,np.asarray([[traces[g,r] for r in ids] for g in gids])

def summary(grid,curves,graphdraw):
    # Bootstrap independent topology clusters. Each cluster includes all its
    # replicate curves, preserving protocol/grid pairing and temporal blocks.
    curves=curves.mean(axis=1)
    means=curves.mean(axis=0)
    peaks=grid[means.argmax(axis=1)]
    bootcurves=curves[graphdraw].mean(axis=1)
    bootpeaks=grid[bootcurves.argmax(axis=2)]
    contrasts={}
    for a,b in [(1,0),(2,0),(3,0),(2,1),(3,1)]:
        delta=bootpeaks[:,a]-bootpeaks[:,b]
        contrasts[f'{MODES[a]}-{MODES[b]}']={
            'shift':float(peaks[a]-peaks[b]),
            'ci95':np.quantile(delta,[.025,.975]).tolist(),
        }
    return dict(peaks=dict(zip(MODES,peaks)),
                peak_ci95=dict(zip(MODES,np.quantile(bootpeaks,[.025,.975],axis=0).T.tolist())),
                contrasts=contrasts,
                endpoint_fraction=dict(zip(MODES,((bootpeaks==grid[0])|(bootpeaks==grid[-1])).mean(axis=0))),
                groups=len(curves))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',default='production')
    args=parser.parse_args()
    folder=HERE/args.folder
    results={}
    all_curves=[]
    for n in (150,300):
        grid,traces=prepare(folder,n)
        ng,nr=traces.shape[:2]
        draw=np.random.default_rng(61987+n).integers(ng,size=(5000,ng))
        result={label:summary(grid,traces[...,i],draw) for i,label in enumerate(LABEL)}
        result['replicates_per_graph']=nr
        results[n]=result
        for i,m in enumerate(MODES):
            for k,beta in enumerate(grid):
                all_curves.append([n,m,beta,*traces[:,:,i,k,:].mean(axis=(0,1))])
    (folder/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    with (folder/'curves.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['nodes','mode','beta',*LABEL]);w.writerows(all_curves)
if __name__=='__main__': main()
