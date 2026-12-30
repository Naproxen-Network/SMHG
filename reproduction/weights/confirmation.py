"""Independent replicate series for four fixed-incidence Fig. 7 conditions."""
import argparse
import json

import numpy as np

from phase import OUT, crossings, simulate

RUNS,SEED,BOOTSTRAP_SEED = 1024, 73065812, 390414
SETTINGS=[(None,0.),(7.,1.),(1.4,0.),(1.4,1.)]
ARCHIVE=OUT/'confirmation_runs.npz'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate',action='store_true')
    if parser.parse_args().simulate:
        simulate(ARCHIVE,RUNS,SEED,SETTINGS,[])
    trajectories=np.load(ARCHIVE)['phase']
    threshold=crossings(trajectories.mean(axis=0))
    contrasts=threshold-threshold[0]
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    repweights=rng.multinomial(RUNS,np.full(RUNS,1/RUNS),size=3000)
    draws=crossings(np.einsum('br,rsg->bsg',repweights,trajectories,optimize=False)/RUNS)
    if not np.isfinite(draws).all():
        raise ValueError('At least one replicate sample did not bracket the crossing')
    changes=draws-draws[:,[0]]
    half=np.quantile(np.max(np.abs(changes[:,1:]-contrasts[None,1:]),axis=1),.95)
    report=dict(runs=RUNS,seed=SEED,bootstrap_seed=BOOTSTRAP_SEED,bootstraps=3000,
                simultaneous_halfwidth=half,phase=[])
    for i,(k,r) in enumerate(SETTINGS):
        report['phase'].append(dict(kappa=k,r=r,theta=threshold[i],delta=contrasts[i],
                                delta_ci=np.quantile(changes[:,i],[.025,.975]).tolist(),
                                simultaneous_ci=[contrasts[i]-half,contrasts[i]+half] if i else [0.,0.]))
    (OUT/'confirmation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
