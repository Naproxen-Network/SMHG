"""Compare the two independent fixed-graph QS scans with the original onset archive."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
HERE=Path(__file__).resolve().parent
REV=HERE.parents[1]
dense=json.loads((REV/'dense_phase.json').read_text())['phase']
retentions=[0,np.exp(-.1),1]
modes=['constant','iid','persistent','frozen'];labels=['Constant','IID','Persistent','Frozen']
weights=[next(row for row in dense if row['kappa'] is None)]
for r in retentions:
    weights.append(next(row for row in dense if row['kappa']==1.4 and np.isclose(row['retention'],r)))
scans=[json.loads((d/'summary.json').read_text())['full_window'] for d in [HERE,HERE/'fine']]
colors=['#454955','#4c83ac','#ce8748','#198a82']
fig,axs=plt.subplots(1,2,figsize=(7.1,2.85),layout='constrained')
plt.rcParams.update({'pdf.fonttype':42})
ax=axs[0];dat=np.genfromtxt(HERE/'fine/curves.csv',names=True,delimiter=',')
for m,name,c in zip(modes,labels,colors):
    ax.plot(dat['beta'],dat[m],color=c,label=name,lw=1.1)
    k=dat[m].argmax();ax.scatter(dat['beta'][k],dat[m][k],s=19,marker='D',c=c)
ax.set(xlabel=r'Transmission parameter, $\beta$',ylabel=r'QS susceptibility, $\chi$')
ax.legend(fontsize=7,frameon=False,ncol=2);ax.set_title('a)  Fixed Fig. 7 topology',fontsize=10)
ax=axs[1];ax.axvline(0,c='grey',ls='--',lw=.7)
rows=[]
for i,(m,name,c) in enumerate(zip(modes,labels,colors)):
    for method,x,ci,beta in [('Prevalence crossing',weights[i]['delta'],weights[i]['delta_ci'],weights[i]['theta'])]+[
        (label,(s['contrasts'][m+'-constant']['shift'] if i else 0),(s['contrasts'][m+'-constant']['ci95'] if i else [0,0]),s['peaks'][m]) for label,s in zip(['QS coarse','QS fine'],scans)]:
        rows.append((name,method,beta,x,*ci))
        if not i or method=='QS coarse': continue
        y=i+(-.12 if method=='QS fine' else .12)
        ax.hlines(y,*ci,color=c,lw=1.4);ax.scatter(x,y,marker='o' if method=='QS fine' else 's',s=25,edgecolor=c,facecolor=c if method=='QS fine' else 'white',zorder=3)
for label,marker,face in [('QS fine','o','#333'),('Prevalence crossing','s','white')]: ax.scatter([],[],marker=marker,edgecolor='#333',facecolor=face,s=20,label=label)
ax.set(yticks=[1,2,3],yticklabels=labels[1:],ylim=(3.75,.5),xlabel='Shift relative to constant');ax.legend(loc='lower right',frameon=False,fontsize=7)
ax.set_title('b)  Independent onset definitions',fontsize=10)
for ax in axs:
    ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8);ax.grid(axis='x',alpha=.15);ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
fig.savefig(HERE/'threshold_comparison.pdf')
with (HERE/'estimates.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['weight_law','estimator','threshold','shift_from_constant','lower95','upper95']);w.writerows(rows)
