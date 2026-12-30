"""Independent paired confirmation on the original Fig. 7 incidence (N=200).
Run with --simulate once, then without arguments to reanalyze the raw archive.
The primary endpoint is the 2% crossing, with three primary memory contrasts.
"""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV))
import phase as sim

RUNS, SIM_SEED, BOOT_SEED = 512, 43086193, 81390473
SETTINGS = [(None, 0.), (1.4, 0.), (1.4, np.exp(-sim.GAMMA)),
            (1.4, np.exp(-sim.GAMMA / 3)), (1.4, np.exp(-sim.GAMMA / 6)), (1.4, 1.)]
NAMES = ['constant', 'iid', 'memory_1', 'memory_3', 'memory_6', 'frozen']
PRIMARY = [('memory_3','constant'), ('memory_3','iid'), ('frozen','constant')]
ARCHIVE = HERE / 'independent_runs.npz'


def crossings(curves, beta, level):
    first = (curves >= level).argmax(axis=-1)
    if np.any(first == 0):
        raise ValueError('At least one crossing is not bracketed.')
    hi = np.take_along_axis(curves, first[..., None], axis=-1)[..., 0]
    lo = np.take_along_axis(curves, (first-1)[..., None], axis=-1)[..., 0]
    return beta[first-1] + (level-lo)*(beta[first]-beta[first-1])/(hi-lo)


def analyze():
    with np.load(ARCHIVE) as archive:
        beta, obs = archive['beta'], archive['phase']
    assert obs.shape == (RUNS, len(SETTINGS), len(beta))
    rng = np.random.default_rng(BOOT_SEED)
    counts = rng.multinomial(RUNS, np.full(RUNS, 1/RUNS), size=4000)
    draws = np.einsum("br,rsg->bsg", counts, obs, optimize=False)/RUNS
    assert np.isfinite(draws).all()
    records = []
    checks = []
    for level in (.01, .02, .04):
        point = crossings(obs.mean(axis=0), beta, level)
        boot = crossings(draws, beta, level)
        for a, label in enumerate(NAMES):
            delta = point[a]-point[0]
            ci = np.quantile(boot[:, a]-boot[:, 0], [.025,.975]); records.append([level,label,point[a],delta,*ci])
        pc = np.array([point[NAMES.index(a)]-point[NAMES.index(b)] for a,b in PRIMARY]); bc=np.column_stack([boot[:,NAMES.index(a)]-boot[:,NAMES.index(b)] for a,b in PRIMARY]); half=np.quantile(abs(bc-pc).max(axis=1),.95)
        for (a,b),d in zip(PRIMARY,pc):
            checks.append([level,a,b,d,d-half,d+half])
    for name, header,rows in [('crossings',['prevalence','condition','beta','shift_vs_constant','lo_pointwise','hi_pointwise'],records),('primary_contrasts',['prevalence','arm','reference','delta','lo_family','hi_family'],checks)]:
        with (HERE/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    print([r for r in checks if r[0]==.02],flush=True)

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--simulate',action='store_true');args=ap.parse_args()
    if args.simulate:
        sim.simulate(output=ARCHIVE,run_count=RUNS,master_seed=SIM_SEED,settings=SETTINGS,secondary=[],workers=2)
    analyze()
