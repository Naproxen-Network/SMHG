"""Repeat all 63 variance/memory cells on the same incidence with new trajectory seeds.

Plot the repeat next to an isolated-group window prediction and a topology-aware
linear response on the same 63 conditions. Predictions are anchored to the constant
crossing, as in the original benchmark. The 256 old pairs remain a comparison.
"""
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from check_memory import HERE, REV, sim
from dense_phase import CONDITIONS, CONCENTRATIONS, RETENTION, DRAW_ORDER
RUNS,SEED=256,67231859
ARCHIVE=HERE/'grid_repeat_runs.npz'

def analyze():
    observations=np.load(ARCHIVE)['phase']
    assert observations.shape==(RUNS,64,len(sim.BETA))
    fit=sim.crossings(observations.mean(axis=0))
    assert np.isfinite(fit).all()
    old=json.loads((REV/'dense_phase.json').read_text())['phase']
    lin=json.loads((REV/'linear_response_dense.json').read_text())['phase']
    assert all(np.isclose([k,r],[cell['kappa'],cell['retention']]).all() for (k,r),cell in zip(CONDITIONS[1:],old[1:]))
    anchor_old=old[0]['theta']
    point=fit[1:]-fit[0]
    network=[]
    exposure=[]
    for k,r in CONDITIONS[1:]:
        matched=[record for record in lin[1:] if np.isclose(record['kappa'],k) and np.isclose(record['retention'],r)]
        if len(matched) != 1 or not np.isfinite(matched[0]['prediction']):
            raise ValueError(f'Missing or ambiguous network prediction at kappa={k}, retention={r}')
        network.append(matched[0]['prediction']-anchor_old)
        exposure.append(sim.window_benchmark(k,r,fit[0])-fit[0])
    with (HERE/'grid_repeat.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['kappa','variance','retention','repeat_beta','repeat_shift','original_shift','single_group_shift','one_source_shift_original_anchor'])
        for j,((k,r),v) in enumerate(zip(CONDITIONS[1:],old[1:])):
            w.writerow([k,v['variance'],r,fit[j+1],point[j],v['delta'],exposure[j],network[j]])
    old_delta=np.array([p['delta'] for p in old[1:]])
    stats={'constant_repeat':float(fit[0]),'constant_original':anchor_old,'rms_map_difference':float(np.sqrt(np.mean((point-old_delta)**2))),'correlation_repeat_original':float(np.corrcoef(point,old_delta)[0,1]),'max_abs_map_difference':float(abs(point-old_delta).max())}
    (HERE/'grid_agreement.json').write_text(json.dumps(stats,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(10.7,3.3),layout='constrained',sharey=True)
    norm=TwoSlopeNorm(0,-55,55)
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#eaecee')
    for ax,z,title in zip(axes,[point,exposure,network],['a)  New simulation','b)  Isolated-group exposure','c)  One-source network growth']):
        im=ax.imshow(np.array(z).reshape(7,9)*1000,origin='lower',cmap=cmap,norm=norm,aspect='auto')
        ax.set_title(title,fontsize=10,loc='left');ax.set_xticks(range(9),['0','1/6','1/3','2/3','1','2','3','6','∞'],fontsize=7.5)
        ax.set_xlabel(r'Memory, $\gamma\tau_w$',fontsize=8)
    axes[0].set_yticks(range(7),[f'{sim.MU*(1-sim.MU)/(k+1):.3f}' for k in CONCENTRATIONS],fontsize=8)
    axes[0].set_ylabel('Group-weight variance',fontsize=9)
    fig.colorbar(im,ax=axes,location='bottom',aspect=44,shrink=.62,label=r'Shift from constant weights, $10^{-3}$')
    fig.savefig(HERE/'phase_predictions.pdf')
    print(stats,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--simulate',action='store_true')
    if ap.parse_args().simulate:
        sim.simulate(output=ARCHIVE,run_count=RUNS,master_seed=SEED,settings=CONDITIONS,secondary=[],kappa_order=DRAW_ORDER,workers=2)
    analyze()
